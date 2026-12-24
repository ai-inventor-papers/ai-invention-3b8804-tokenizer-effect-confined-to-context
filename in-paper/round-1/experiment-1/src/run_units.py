"""Units stage: train tokenizers, fit n-gram models, store one npz per unit (see SPEC.md)."""
from __future__ import annotations

import config  # noqa: F401  -- must be first: pins the thread env vars

import csv
from collections import Counter
import gc
import json
import math
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np
import pyarrow.parquet as pq
from loguru import logger
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import rankdata

CODE_VERSION = "units-v1"
MAXFUN = 150
COMP_LIMIT = 500_000
SMOOTHERS = ("kn", "wb")
TOKS = ("bpe", "unigram")
STAGES = ("ref", "tuning_check", "determinism", "batch1", "batch2", "dsep", "interp", "ts")
BOUNDS_D = ((1e-6, 1.0), (1e-6, 2.0), (1e-6, 3.0))


class Unit(NamedTuple):
    corpus: str
    rep: int
    tok: str
    V: int
    variant: str  # main | dsep | ts500k | interp
    orders: tuple[int, ...]

    @property
    def uid(self) -> str:
        base = f"{self.corpus}_r{self.rep}_{self.tok}_V{self.V}_{self.variant}"
        return f"{base}_n{self.orders[0]}" if self.variant == "interp" else base


def npz_path(mode: str, u: Unit) -> Path:
    return config.paths(mode).UNITS / f"{u.uid}.npz"


def perword_path(mode: str, u: Unit) -> Path:
    return config.paths(mode).PERWORD / f"{u.uid}.npy"


# ---------------------------------------------------------------------------
# Data (each process caches only the last (corpus, rep))
# ---------------------------------------------------------------------------
_CACHE: dict[tuple[str, str, int], dict[str, Any]] = {}
_SHA: dict[tuple[str, str, int], dict[str, str]] = {}


def data_shas(mode: str, corpus: str, rep: int) -> dict[str, str]:
    key = (mode, corpus, rep)
    if key not in _SHA:
        shas = {s: config.sha256_file(config.counts_path(mode, corpus, rep, s)) for s in config.SPLITS}
        shas["docs"] = config.sha256_file(config.docs_path(mode, corpus, rep))
        _SHA[key] = shas
    return _SHA[key]


def read_counts(mode: str, corpus: str, rep: int, split: str) -> tuple[list[str], np.ndarray]:
    t = pq.read_table(config.counts_path(mode, corpus, rep, split))
    return t.column("word").to_pylist(), t.column("count").to_numpy().astype(np.int64)


def load_data(mode: str, corpus: str, rep: int) -> dict[str, Any]:
    key = (mode, corpus, rep)
    if key in _CACHE:
        return _CACHE[key]
    _CACHE.clear()
    gc.collect()
    data: dict[str, Any] = {s: read_counts(mode, corpus, rep, s) for s in config.SPLITS}
    test_words, test_counts = data["test"]
    col = {w: i for i, w in enumerate(test_words)}
    t = pq.read_table(config.docs_path(mode, corpus, rep), filters=[("split", "=", "test")])
    doc_ids, rows = np.unique(t.column("doc_id").to_numpy().astype(np.int64), return_inverse=True)
    cols = np.fromiter((col[w] for w in t.column("word").to_pylist()), dtype=np.int64, count=t.num_rows)
    mat = sparse.csr_matrix((t.column("count").to_numpy().astype(np.float64), (rows, cols)),
                            shape=(len(doc_ids), len(test_words)))
    if not np.array_equal(np.asarray(mat.sum(axis=0)).ravel(), test_counts.astype(np.float64)):
        raise AssertionError(f"{corpus} r{rep}: test document counts do not add up to the test table")
    data["doc_ids"], data["mat"] = doc_ids, mat
    data["doc_tokens"] = np.asarray(mat.sum(axis=1)).ravel()
    _CACHE[key] = data
    return data


def settings_hash(mode: str, u: Unit) -> str:
    shas = data_shas(mode, u.corpus, u.rep)
    train = "train500k" if u.variant == "ts500k" else "train"
    payload = {"code": CODE_VERSION, "data": [shas[train], shas["dev"], shas["test"], shas["docs"]],
               "corpus": u.corpus, "rep": u.rep, "tok": u.tok, "V": u.V, "variant": u.variant,
               "orders": list(u.orders), "maxfun": MAXFUN, "comp_limit": COMP_LIMIT}
    return config.sha256_bytes(json.dumps(payload, sort_keys=True).encode())


def full_orders(mode: str, tok: str) -> tuple[int, ...]:
    cfg = config.get_config(mode)
    return cfg.CHAR_ORDERS if tok == "char" else cfg.PIECE_ORDERS


def is_done(mode: str, u: Unit) -> bool:
    """npz + perword exist and the settings match (a run with more orders also counts)."""
    f = npz_path(mode, u)
    if not (f.exists() and perword_path(mode, u).exists()):
        return False
    ok = {settings_hash(mode, u)}
    if u.variant != "interp":
        ok.add(settings_hash(mode, u._replace(orders=full_orders(mode, u.tok))))
    try:
        return load_meta(f)["settings_hash"] in ok
    except Exception as e:  # truncated / foreign file: recompute
        logger.warning(f"unreadable unit {f.name}: {e!r}")
        return False


def load_meta(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["meta"]))


# ---------------------------------------------------------------------------
# One unit
# ---------------------------------------------------------------------------
def build_model(mode: str, u: Unit, workdir: Path) -> dict[str, Any]:
    """Train the tokenizer once and build the NGram object over U = train|dev|test."""
    import ngram
    import tok

    data = load_data(mode, u.corpus, u.rep)
    tr_words, tr_counts = data["train500k" if u.variant == "ts500k" else "train"]
    dev_words, dev_counts = data["dev"]
    test_words = data["test"][0]
    t0 = time.time()
    if u.tok == "char":
        tokenizer = tok.char_tokenizer()
    else:
        workdir.mkdir(parents=True, exist_ok=True)
        tokenizer = tok.train_tokenizer(tr_words, tr_counts, u.V, u.tok,
                                        "dsep" if u.variant == "dsep" else "main", workdir, u.uid)
    seconds_tok = time.time() - t0
    universe = sorted(set(tr_words).union(dev_words, test_words))
    index = {w: i for i, w in enumerate(universe)}
    train_arr = np.zeros(len(universe), dtype=np.int64)
    train_arr[[index[w] for w in tr_words]] = tr_counts
    dev_arr = np.zeros(len(universe), dtype=np.int64)
    dev_arr[[index[w] for w in dev_words]] = dev_counts
    test_idx = np.fromiter((index[w] for w in test_words), dtype=np.int64, count=len(test_words))
    t1 = time.time()
    seqs = tokenizer.encode(universe)
    seconds_tok += time.time() - t1
    model = ngram.NGram(seqs, tokenizer.V_actual, train_arr, max(u.orders))
    return {"data": data, "tokenizer": tokenizer, "seqs": seqs, "model": model, "train": train_arr,
            "dev": dev_arr, "test_idx": test_idx, "seconds_tok": seconds_tok,
            "train_words": tr_words, "train_counts": tr_counts}


def _corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(Pearson, Spearman); nan if undefined."""
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan")
    return (float(np.corrcoef(x, y)[0, 1]),
            float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]))


def evaluate(mode: str, u: Unit, workdir: Path) -> tuple[dict[str, Any], np.ndarray]:
    """All results of one unit as (arrays for the npz, per-word test log2 P)."""
    t0 = time.time()
    b = build_model(mode, u, workdir)
    model, tokenizer, data = b["model"], b["tokenizer"], b["data"]
    test_idx, dev = b["test_idx"], b["dev"]
    test_words, test_counts = data["test"]
    orders = list(u.orders)
    o, mo, nt = len(orders), max(orders), len(test_words)

    f2 = lambda: np.full((2, o), np.nan)  # noqa: E731
    res: dict[str, np.ndarray] = {k: f2() for k in ("ce_dev", "ce_test", "ce_seen", "ce_unseen",
                                                    "pear_seen", "pear_unseen", "spear_seen", "spear_unseen")}
    S = np.zeros(o, dtype=np.int64)
    comp = np.full(o, np.nan)
    disc = np.full((o, mo, 3), np.nan)
    disc0 = np.full((o, mo, 3), np.nan)
    ce0 = np.full(o, np.nan)
    nfev = np.zeros(o, dtype=np.int64)
    n_bounds = np.zeros(o, dtype=np.int64)
    conv = np.zeros(o, dtype=bool)
    flags = [""] * o
    perword = np.zeros((2, o, nt), dtype=np.float32)
    doc_loss = np.zeros((2, o, len(data["doc_ids"])))

    seen = b["train"][test_idx] > 0
    cnt = test_counts.astype(np.float64)
    freq = test_counts >= 5
    log_cnt = np.log2(cnt)
    groups = {"seen": seen, "unseen": ~seen}
    dev_f = dev.astype(np.float64)

    wb = model.wb_logprobs(orders)
    ml_max = 0.0
    for j, n in enumerate(orders):
        tuned = model.tune_kn(n, dev, maxfun=MAXFUN)
        disc[j, :n] = tuned["D"]
        disc0[j, :n] = tuned["D_init"]
        ce0[j], nfev[j], n_bounds[j] = tuned["ce_dev_init"], tuned["nfev"], tuned["n_at_bounds"]
        conv[j], flags[j] = bool(tuned["converged"]), str(tuned["flag"])
        for s, lp in enumerate((model.kn_logprobs(n, tuned["D"]), wb[n])):
            test_lp = lp[test_idx]
            if not np.all(np.isfinite(test_lp)):
                raise AssertionError(f"non-finite test log2 P ({SMOOTHERS[s]}, n={n})")
            dev_mask = dev_f > 0
            res["ce_dev"][s, j] = -np.dot(dev_f[dev_mask], lp[dev_mask]) / dev_f.sum()
            res["ce_test"][s, j] = -np.dot(cnt, test_lp) / cnt.sum()
            for g, mask in groups.items():
                if mask.any():
                    res[f"ce_{g}"][s, j] = -np.dot(cnt[mask], test_lp[mask]) / cnt[mask].sum()
                m = mask & freq
                res[f"pear_{g}"][s, j], res[f"spear_{g}"][s, j] = _corr(test_lp[m], log_cnt[m])
            perword[s, j] = test_lp
            doc_loss[s, j] = data["mat"] @ (-test_lp)
        if abs(res["ce_dev"][0, j] - tuned["ce_dev"]) > 1e-8:
            raise AssertionError(f"tuned dev CE mismatch at n={n}: {tuned['ce_dev']} vs {res['ce_dev'][0, j]}")
        S[j] = model.S(n)
        if S[j] <= COMP_LIMIT:
            comp[j] = model.compressed_bytes(n, tokenizer.pieces)
        err = float(model.ml_check(n, dev))
        if not err < 1e-9:
            raise AssertionError(f"unsmoothed check failed at n={n}: max error {err}")
        ml_max = max(ml_max, err)

    test_seqs = [b["seqs"][i] for i in test_idx]
    pieces = tokenizer.pieces
    seg = "\n".join(" ".join(pieces[s] for s in q) for q in test_seqs)
    tr_words, tr_counts = b["train_words"], b["train_counts"]
    train_sha = config.sha256_bytes("".join(f"{w}\t{c}\n" for w, c in zip(tr_words, tr_counts.tolist())).encode())

    meta = {"corpus": u.corpus, "rep": u.rep, "tok": u.tok, "V_requested": u.V,
            "V_actual": int(tokenizer.V_actual), "variant": u.variant, "train_sha256": train_sha,
            "settings_hash": settings_hash(mode, u), "predictions_sha256": config.predictions_sha256(),
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "versions": config.library_versions(),
            "hard_vocab_limit": bool(tokenizer.hard_vocab_limit),
            "dsep_fallback": bool(tokenizer.dsep_fallback),
            "train_types": len(tr_words), "train_tokens": int(tr_counts.sum()),
            "dev_tokens": int(dev.sum()), "test_tokens": int(test_counts.sum()), "ml_max_err": ml_max,
            "seconds_tok": round(b["seconds_tok"], 3), "seconds": round(time.time() - t0, 3)}
    arrays: dict[str, Any] = dict(res)
    arrays.update(
        meta=np.array(json.dumps(meta)), orders=np.array(orders, dtype=np.int64),
        S=S, S_plus1=S + 1, comp_bytes=comp,
        n_corr_seen=np.int64((seen & freq).sum()), n_corr_unseen=np.int64((~seen & freq).sum()),
        discounts=disc, discounts_init=disc0, ce_dev_init=ce0, nfev=nfev, n_at_bounds=n_bounds,
        converged=conv, tune_flag=np.array(flags, dtype=str),
        doc_ids=data["doc_ids"], doc_tokens=data["doc_tokens"], doc_loss=doc_loss,
        pieces_per_test_word=np.array([len(q) for q in test_seqs], dtype=np.int16),
        seg=np.array(seg))
    return arrays, perword


def _atomic_save(path: Path, writer: Callable[[Any], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        writer(f)
    os.replace(tmp, path)


def compute_unit(mode: str, u: Unit) -> dict[str, Any]:
    """Compute and store one unit; returns a small summary (never raises)."""
    t0 = time.time()
    try:
        arrays, perword = evaluate(mode, u, config.paths(mode).SPMDIR)
        _atomic_save(perword_path(mode, u), lambda f: np.save(f, perword))
        _atomic_save(npz_path(mode, u), lambda f: np.savez_compressed(f, **arrays))
        meta = json.loads(str(arrays["meta"]))
        return {"uid": u.uid, "ok": True, "seconds_tok": meta["seconds_tok"], "seconds": time.time() - t0}
    except Exception:
        return {"uid": u.uid, "ok": False, "error": traceback.format_exc(), "seconds": time.time() - t0}


# ---------------------------------------------------------------------------
# Worker tasks for the checks
# ---------------------------------------------------------------------------
def tuning_check_task(mode: str, u: Unit, orders: tuple[int, ...]) -> list[dict[str, float]]:
    b = build_model(mode, u, config.paths(mode).SPMDIR / "tuning_check")
    model, dev = b["model"], b["dev"]
    rows = []
    for n in orders:
        tuned = model.tune_kn(n, dev, maxfun=MAXFUN)
        start = model.closed_form_discounts(n)
        closed = model.dev_ce_and_grad(n, start, dev)[0]
        powell = minimize(lambda x: model.dev_ce_and_grad(n, x.reshape(n, 3), dev)[0], start.ravel(),
                          method="Powell", bounds=BOUNDS_D * n,
                          options={"maxfev": max(4000, 1000 * n), "xtol": 1e-6, "ftol": 1e-10})
        rows.append({"n": n, "tuned": float(tuned["ce_dev"]), "closed": float(closed),
                     "powell": float(powell.fun), "powell_nfev": int(powell.nfev)})
    return rows


def determinism_task(mode: str, u: Unit) -> dict[str, Any]:
    arrays, _ = evaluate(mode, u, config.paths(mode).SPMDIR / "determinism")
    return {k: arrays[k] for k in ("orders", "seg", "ce_dev", "ce_test")}


# ---------------------------------------------------------------------------
# Interpolation check
# ---------------------------------------------------------------------------
def grid_points(mode: str, corpus: str, tok: str, n: int) -> list[dict[str, float]]:
    """(V, S, ce_dev, ce_test) of KN order n from replicate-0 main GRID units, ordered by V."""
    pts = []
    for V in config.get_config(mode).V_GRID:
        u = Unit(corpus, 0, tok, V, "main", (n,))
        f = npz_path(mode, u)
        if not f.exists():
            continue
        with np.load(f, allow_pickle=False) as z:
            orders = z["orders"].tolist()
            if n not in orders:
                continue
            j = orders.index(n)
            pts.append({"V": V, "S": float(z["S"][j]), "ce_dev": float(z["ce_dev"][0, j]),
                        "ce_test": float(z["ce_test"][0, j])})
    return pts


def _interp(lo: dict[str, float], hi: dict[str, float], S: float, key: str) -> float:
    if hi["S"] == lo["S"]:
        return lo[key]
    a = (math.log(S) - math.log(lo["S"])) / (math.log(hi["S"]) - math.log(lo["S"]))
    return (1 - a) * lo[key] + a * hi[key]


def bracket(mode: str, corpus: str, tok: str, n: int, B: int) -> tuple[dict, dict] | None:
    """Neighbouring grid pair (both present) straddling B; lowest interpolated dev CE if several."""
    pts = grid_points(mode, corpus, tok, n)
    grid = list(config.get_config(mode).V_GRID)
    pairs = [(a, b) for a, b in zip(pts, pts[1:])
             if grid.index(b["V"]) == grid.index(a["V"]) + 1 and (a["S"] - B) * (b["S"] - B) <= 0]
    return min(pairs, key=lambda p: _interp(p[0], p[1], B, "ce_dev")) if pairs else None


def interp_task(mode: str, corpus: str, tok: str, n: int, B: int) -> dict[str, Any]:
    row: dict[str, Any] = {"corpus": corpus, "tok": tok, "n": n, "B": B, "V_direct": "", "S_direct": "",
                           "ce_direct": "", "ce_interp": "", "diff": "", "n_trainings": 0,
                           "status": "unattainable", "failed": ""}
    pair = bracket(mode, corpus, tok, n, B)
    if pair is None:
        return row
    lo, hi = pair
    lo_V, hi_V, lo_below = lo["V"], hi["V"], lo["S"] <= B
    best: tuple[float, int, float, float] | None = None  # (rel err, V, S, ce_test)
    while row["n_trainings"] < 6:
        V = int(round(math.sqrt(lo_V * hi_V)))
        if V in (lo_V, hi_V):
            break
        u = Unit(corpus, 0, tok, V, "interp", (n,))
        if not is_done(mode, u):
            r = compute_unit(mode, u)
            if not r["ok"]:
                row.update(status="failed", failed=f"{u.uid}: {r['error']}")
                return row
            logger.info(f"interp unit {u.uid}: tok {r['seconds_tok']:.1f}s total {r['seconds']:.1f}s")
        row["n_trainings"] += 1
        with np.load(npz_path(mode, u), allow_pickle=False) as z:
            S, ce = float(z["S"][0]), float(z["ce_test"][0, 0])
        err = abs(S - B) / B
        if best is None or err < best[0]:
            best = (err, V, S, ce)
        if err <= 0.02:
            break
        if (S <= B) == lo_below:
            lo_V = V
        else:
            hi_V = V
    if best is None:
        row["status"] = "no_intermediate_V"
        return row
    err, V, S, ce = best
    ce_i = _interp(lo, hi, S, "ce_test")
    row.update(V_direct=V, S_direct=int(S), ce_direct=ce, ce_interp=ce_i, diff=ce - ce_i,
               status="ok" if err <= 0.02 else "tolerance_not_reached")
    return row


# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------
def _init_worker(mode: str) -> None:
    config.setup_logging(mode, "units")


def make_pool(mode: str, workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                               initializer=_init_worker, initargs=(mode,))


class Runner:
    def __init__(self, mode: str, workers: int) -> None:
        self.mode, self.workers = mode, workers
        self.pool = make_pool(mode, workers)
        self.failed: list[str] = []
        self.total = 0
        self.done = 0
        self.busy = 0.0

    def fail(self, what: str, err: str) -> None:
        self.failed.append(what)
        logger.error(f"FAILED {what}:\n{err}")

    def map(self, fn: Callable, jobs: Sequence[tuple[str, tuple]], on_result: Callable[[str, Any], None]) -> None:
        """Run (name, args) jobs in order; survive exceptions and a dying worker (one retry)."""
        pending = list(jobs)
        for attempt in range(2):
            broken: list[tuple[str, tuple]] = []
            futures: dict[Any, tuple[str, tuple]] = {}
            for name, args in pending:
                try:
                    futures[self.pool.submit(fn, *args)] = (name, args)
                except BrokenProcessPool:
                    broken.append((name, args))
            for fut in as_completed(futures):
                name, args = futures[fut]
                try:
                    on_result(name, fut.result())
                except BrokenProcessPool:
                    broken.append((name, args))
                except Exception:
                    self.fail(name, traceback.format_exc())
            if not broken:
                return
            logger.error(f"worker pool broke; {len(broken)} jobs left (attempt {attempt + 1})")
            self.pool.shutdown(cancel_futures=True)
            self.pool = make_pool(self.mode, 1 if attempt == 0 else self.workers)
            pending = broken
        for name, _ in pending:
            self.fail(name, "worker process died twice")

    def _unit_done(self, name: str, r: dict[str, Any]) -> None:
        self.done += 1
        self.busy += r["seconds"]
        eta = self.busy / self.done * max(self.total - self.done, 0) / self.workers
        if r["ok"]:
            logger.info(f"unit {name}: tok {r['seconds_tok']:.1f}s total {r['seconds']:.1f}s | "
                        f"{self.done}/{self.total} | ETA {eta / 60:.1f} min")
        else:
            self.fail(name, r["error"])
            logger.info(f"unit {name}: failed after {r['seconds']:.1f}s | {self.done}/{self.total} | "
                        f"ETA {eta / 60:.1f} min")

    def units(self, units: Sequence[Unit]) -> None:
        jobs, skipped = [], 0
        for u in units:
            try:
                if is_done(self.mode, u):
                    skipped += 1
                    self.done_skip()
                    continue
            except Exception:
                self.fail(u.uid, traceback.format_exc())
                continue
            jobs.append((u.uid, (self.mode, u)))
        if skipped:
            logger.info(f"{skipped} units already complete (resume)")
        self.map(compute_unit, jobs, self._unit_done)

    def done_skip(self) -> None:
        self.total = max(self.total - 1, self.done)


def stage_units(mode: str, stage: str, orders_max: int | None, skip_v: set[int]) -> list[Unit]:
    cfg = config.get_config(mode)
    orders = tuple(n for n in cfg.PIECE_ORDERS if orders_max is None or n <= orders_max)
    cr = [(c, r) for r in config.REPS for c in config.CORPORA]
    grid_v = lambda vs: [v for v in vs if v not in skip_v]  # noqa: E731
    if stage == "ref":
        return [Unit("wikitext", 0, t, cfg.REF_V, "main", orders) for t in TOKS]
    if stage in ("batch1", "batch2"):
        vs = grid_v(cfg.V_BATCH1 if stage == "batch1" else cfg.V_BATCH2)
        out = [Unit(c, r, t, V, "main", orders) for c, r in cr for V in vs for t in TOKS]
        if stage == "batch1":
            out += [Unit(c, r, "char", 27, "main", cfg.CHAR_ORDERS) for c, r in cr]
        return out
    if stage == "dsep":
        return [Unit(c, 0, t, V, "dsep", orders) for c in config.CORPORA for V in grid_v(cfg.V_GRID) for t in TOKS]
    if stage == "ts":
        return [Unit(c, r, t, V, "ts500k", orders) for c, r in cr for V in grid_v(cfg.TS_V) for t in TOKS]
    return []


# ---------------------------------------------------------------------------
# Stages with checks
# ---------------------------------------------------------------------------
def write_reference_cells(mode: str, run: Runner) -> None:
    cfg = config.get_config(mode)
    cells: dict[str, Any] = {"smoother": "wb", "corpus": "wikitext", "rep": 0, "V": cfg.REF_V,
                             "versions": config.library_versions(), "tokenizers": {}}
    for u in stage_units(mode, "ref", None, set()):
        if not npz_path(mode, u).exists():
            run.fail("reference_cells", f"missing {u.uid}")
            return
        with np.load(npz_path(mode, u), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            orders = z["orders"].tolist()
            cells["tokenizers"][u.tok] = {
                "train_sha256": meta["train_sha256"], "V_actual": meta["V_actual"],
                "orders": {str(n): {"ce_test": float(z["ce_test"][1, orders.index(n)]),
                                    "ce_dev": float(z["ce_dev"][1, orders.index(n)]),
                                    "S": int(z["S"][orders.index(n)])} for n in (1, 2, 3) if n in orders}}
    config.atomic_write_json(config.paths(mode).RES / "reference_cells.json", cells)
    logger.info("wrote reference_cells.json")


def tuning_check(mode: str, run: Runner, orders_max: int | None) -> None:
    u = stage_units(mode, "ref", orders_max, set())[0]
    orders = tuple(n for n in (1, 2, 4) if n in u.orders)

    def done(_: str, rows: list[dict[str, float]]) -> None:
        worst = max(max(r["tuned"] - r["closed"], abs(r["tuned"] - r["powell"])) for r in rows)
        passed = all(r["tuned"] <= r["closed"] + 1e-12 and abs(r["tuned"] - r["powell"]) <= 0.002 for r in rows)
        gap = max(abs(r["tuned"] - r["powell"]) for r in rows)
        note = "; ".join(f"n={r['n']} tuned={r['tuned']:.6f} closed={r['closed']:.6f} powell={r['powell']:.6f} "
                         f"(nfev {r['powell_nfev']})" for r in rows)
        config.add_check(mode, "tuning_check", gap, 0.002, passed,
                         f"max |tuned-Powell| bits; also tuned<=closed form. {note}")
        logger.info(f"tuning check pass={passed} (worst {worst:.2e}): {note}")

    run.map(tuning_check_task, [("tuning_check", (mode, u, orders))], done)


def determinism_check(mode: str, run: Runner, orders_max: int | None) -> None:
    units = stage_units(mode, "ref", orders_max, set())
    results: dict[str, bool] = {}
    fresh = make_pool(mode, 1)  # new spawned process
    try:
        for u in units:
            try:
                r = fresh.submit(determinism_task, mode, u).result()
                with np.load(npz_path(mode, u), allow_pickle=False) as z:
                    k = [z["orders"].tolist().index(n) for n in r["orders"].tolist()]
                    results[u.uid] = bool(
                        str(z["seg"]) == str(r["seg"])
                        and np.array_equal(z["ce_dev"][:, k], r["ce_dev"])
                        and np.array_equal(z["ce_test"][:, k], r["ce_test"]))
            except Exception:
                run.fail(f"determinism {u.uid}", traceback.format_exc())
    finally:
        fresh.shutdown()
    n_diff = sum(not v for v in results.values())
    config.add_check(mode, "determinism", n_diff, 0, n_diff == 0 and len(results) == len(units),
                     f"units differing in seg/ce_dev/ce_test after a fresh-process recompute ({len(results)}/{len(units)} compared)")
    logger.info(f"determinism: {results}")


def interp_stage(mode: str, run: Runner, orders_max: int | None) -> None:
    cfg = config.get_config(mode)
    jobs = [(f"interp {c} {t} n{n} B{B}", (mode, c, t, n, B))
            for c in config.CORPORA for t in TOKS for n, B in cfg.FIXED]
    rows: list[dict[str, Any]] = []

    def done(name: str, row: dict[str, Any]) -> None:
        if row["failed"]:
            run.fail(name, row["failed"])
        rows.append(row)
        logger.info(f"{name}: {row['status']} V={row['V_direct']} diff={row['diff']} trainings={row['n_trainings']}")

    run.map(interp_task, jobs, done)
    rows.sort(key=lambda r: (r["corpus"], r["tok"], r["n"], r["B"]))
    res = config.paths(mode).RES
    tmp = res / ".interp_check.csv.tmp"
    cols = ["corpus", "tok", "n", "B", "V_direct", "S_direct", "ce_direct", "ce_interp", "diff",
            "n_trainings", "status"]
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, res / "interp_check.csv")

    diffs = [abs(r["diff"]) for r in rows if r["diff"] != ""]
    bad = sorted({(r["corpus"], r["n"], r["B"]) for r in rows if r["diff"] != "" and abs(r["diff"]) > 0.01})
    extra: dict[tuple[str, int], None] = {}
    for corpus, n, B in bad:
        for t in TOKS:
            pair = bracket(mode, corpus, t, n, B)
            if pair:
                V = int(round(math.sqrt(pair[0]["V"] * pair[1]["V"])))
                if V not in cfg.V_GRID:
                    extra[(corpus, V)] = None
    orders = tuple(n for n in cfg.PIECE_ORDERS if orders_max is None or n <= orders_max)
    mids = [Unit(c, r, t, V, "main", orders) for c, V in extra for r in config.REPS for t in TOKS]
    if mids:
        logger.warning(f"interpolation error > 0.01 bits for {bad}: adding midpoint V (corpus, V) = "
                       f"{list(extra)} as {len(mids)} main units")
        run.total += len(mids)
        run.units(mids)
    n_status = {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}
    value = max(diffs) if diffs else None
    config.add_check(mode, "interpolation_check", value, 0.01, bool(diffs) and value <= 0.01,
                     f"max |direct-interpolated| KN test CE bits; rows {n_status}; midpoints added: "
                     f"{sorted(extra) if mids else 'no'}")


def aggregate_checks(mode: str, run: Runner) -> None:
    """Checks over every unit currently on disk."""
    files = sorted(config.paths(mode).UNITS.glob("*.npz"))
    ml_max, n_dsep, n_fallback, n_soft, n_cells, n_powell, n_flag = 0.0, 0, 0, 0, 0, 0, 0
    worse: list[tuple[float, str]] = []
    first_time, shas = math.inf, set()
    for f in files:
        try:
            with np.load(f, allow_pickle=False) as z:
                m = json.loads(str(z["meta"]))
                flags, ce_dev, orders = z["tune_flag"].tolist(), z["ce_dev"], z["orders"].tolist()
        except Exception:
            run.fail(f"read {f.name}", traceback.format_exc())
            continue
        ml_max = max(ml_max, m["ml_max_err"])
        n_dsep += m["variant"] == "dsep"
        n_fallback += m["variant"] == "dsep" and m["dsep_fallback"]
        n_soft += not m["hard_vocab_limit"]
        n_flag += sum(x != "" for x in flags)
        n_powell += sum(x == "powell" for x in flags)
        n_cells += len(orders)
        for j, n in enumerate(orders):
            if ce_dev[0, j] > ce_dev[1, j]:
                worse.append((float(ce_dev[0, j] - ce_dev[1, j]), f"{f.stem} n={n}"))
        first_time = min(first_time, datetime.fromisoformat(m["time_utc"]).timestamp())
        shas.add(m["predictions_sha256"])
    if not files:
        return
    worse.sort(reverse=True)
    config.add_check(mode, "unsmoothed_max_err", ml_max, 1e-9, ml_max < 1e-9, f"max over {len(files)} units")
    config.add_check(mode, "dsep_assertions", n_dsep, None, n_dsep > 0,
                     f"dsep units whose '$'-separate assertions passed; fallback (appended '$') used in {n_fallback}")
    config.add_check(mode, "hard_vocab_limit_false_count", n_soft, None, True, f"of {len(files)} units")
    config.add_check(mode, "tune_failures", n_flag, 0, n_powell == 0,
                     f"(unit, order) cells with a restart/Powell flag out of {n_cells}; Powell fallbacks: {n_powell}")
    frac = len(worse) / n_cells if n_cells else 0.0
    by_n = dict(sorted(Counter(name.rsplit("n=", 1)[1] for _, name in worse).items()))
    config.add_check(mode, "kn_dev_worse_than_wb", round(frac, 4), 0.05, frac <= 0.05,
                     f"fraction of (unit, order) cells with tuned KN dev CE > WB dev CE ({len(worse)} of {n_cells}); "
                     f"the plan says 'rarely' and gives no number, 5% is our reading. Cells by order: {by_n}; "
                     f"max excess {worse[0][0] if worse else 0.0:.5f} bits; largest: "
                     + ("; ".join(f"{name} +{d:.5f}" for d, name in worse[:5]) or "none"))
    before = config.PREDICTIONS.stat().st_mtime <= first_time + 1
    same = shas == {config.predictions_sha256()}
    config.add_check(mode, "predictions_frozen_before_units", config.predictions_sha256(), None, before and same,
                     f"mtime before first stored unit: {before}; sha256 identical in all units: {same}")


def only_timing(mode: str, run: Runner, orders_max: int | None, skip_v: set[int]) -> None:
    cfg = config.get_config(mode)
    vs = (100, 1000, 11000) if mode == "full" else (60, 220, 500)
    orders = tuple(n for n in cfg.PIECE_ORDERS if orders_max is None or n <= orders_max)
    units = [Unit("wikitext", 0, t, V, "main", orders) for V in vs for t in TOKS]
    secs: dict[tuple[str, int], float] = {}

    def done(name: str, r: dict[str, Any]) -> None:
        run._unit_done(name, r)
        if r["ok"]:
            u = next(x for x in units if x.uid == name)
            secs[(u.tok, u.V)] = r["seconds"]

    run.total = len(units)
    run.map(compute_unit, [(u.uid, (mode, u)) for u in units], done)  # always recompute, for timing
    if len(secs) < len(units):
        return
    per_v = [np.mean([secs[(t, V)] for t in TOKS]) for V in vs]
    est = lambda V: float(np.interp(math.log(V), np.log(vs), per_v))  # noqa: E731
    total = 0.0
    for stage in ("batch1", "batch2", "dsep", "ts"):
        s = sum(est(100 if u.tok == "char" else u.V) for u in stage_units(mode, stage, orders_max, skip_v))
        logger.info(f"projected {stage}: {s / run.workers / 60:.1f} min")
        total += s
    interp = 2 * len(TOKS) * len(cfg.FIXED) * 4 * per_v[1]
    logger.info(f"projected interp (4 trainings each, upper bound): {interp / run.workers / 60:.1f} min")
    for (t, V), s in sorted(secs.items()):
        logger.info(f"timing {t} V={V}: {s:.1f}s")
    logger.info(f"projected queue total: {(total + interp) / run.workers / 60:.1f} min with {run.workers} workers "
                "(ts units priced as main units)")


def run(mode: str, stages: Sequence[str] | None = None, workers: int = 2, orders_max: int | None = None,
        skip_v: Sequence[int] = (), timing: bool = False) -> list[str]:
    """Run the units stage; returns the list of failed units/checks."""
    predictions = config.predictions_sha256()  # raises if missing: the gate
    config.paths(mode).ensure()
    config.setup_logging(mode, "units")
    stages = list(stages or STAGES)
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"unknown stages {sorted(unknown)}; known: {STAGES}")
    skip = set(skip_v)
    t0 = time.time()
    logger.info(f"units start: mode={mode} stages={stages} workers={workers} orders_max={orders_max} "
                f"skip_v={sorted(skip)} predictions_sha256={predictions}")
    runner = Runner(mode, workers)
    try:
        if timing:
            only_timing(mode, runner, orders_max, skip)
        else:
            queued: set[str] = set()
            plan: dict[str, list[Unit]] = {}
            for stage in STAGES:
                if stage in stages:
                    plan[stage] = [u for u in stage_units(mode, stage, orders_max, skip) if u.uid not in queued]
                    queued.update(u.uid for u in plan[stage])
            runner.total = len(queued)
            for stage, units in plan.items():
                logger.info(f"--- stage {stage} ({len(units)} units)")
                t_stage = time.time()
                try:
                    if stage == "tuning_check":
                        tuning_check(mode, runner, orders_max)
                    elif stage == "determinism":
                        determinism_check(mode, runner, orders_max)
                    elif stage == "interp":
                        interp_stage(mode, runner, orders_max)
                    else:
                        runner.units(units)
                        if stage == "ref":
                            write_reference_cells(mode, runner)
                except Exception:
                    runner.fail(f"stage {stage}", traceback.format_exc())
                logger.info(f"--- stage {stage} done in {time.time() - t_stage:.1f}s")
            aggregate_checks(mode, runner)
            config.add_check(mode, "failed_units", len(runner.failed), 0, not runner.failed,
                             f"last units run, stages {stages}: {runner.failed[:20]}")
    finally:
        runner.pool.shutdown(cancel_futures=True)
    logger.info(f"units finished in {time.time() - t0:.1f}s; {len(runner.failed)} failed")
    for name in runner.failed:
        logger.error(f"failed: {name}")
    return runner.failed
