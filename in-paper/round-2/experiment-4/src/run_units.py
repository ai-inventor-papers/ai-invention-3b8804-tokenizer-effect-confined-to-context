#!/usr/bin/env python3
"""Grid driver and midpoint check (docs/plan.md sections 5 and 8; formats in docs/interfaces.md).

Usage: .venv/bin/python run_units.py --config configs/full.json [cut flags]
       .venv/bin/python run_units.py --config configs/smoke.json --verify <uid>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import functools
import hashlib
import json
import math
import multiprocessing
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from loguru import logger
from scipy import sparse, stats

import tok
from interp import interpolate
from ngram import NGram

ROOT = Path(__file__).resolve().parent
VARIANTS = ("unigram_nolone", "unigram_longest")
SMOOTHERS = ("KN", "WB")
CHARS = ("char27", "char52")
_DATA: dict = {}


# ---------------------------------------------------------------- data and one unit

def load_data(data_dir: str, corpus: str, rep: int) -> dict:
    """Tables of one replicate over U = sorted(train|dev|test words); cached per process."""
    key = (data_dir, corpus, rep)
    if key in _DATA:
        return _DATA[key]
    _DATA.clear()
    d = ROOT / data_dir / corpus / f"rep{rep}"
    tables = {}
    for split in ("train", "dev", "test"):
        t = pq.read_table(d / f"{split}_counts.parquet")
        tables[split] = (t.column("word").to_pylist(), t.column("count").to_numpy())
    words = sorted(set().union(*(w for w, _ in tables.values())))
    pos = {w: i for i, w in enumerate(words)}
    out = dict(words=words)
    for split, (w, c) in tables.items():
        idx = np.fromiter((pos[x] for x in w), dtype=np.int64, count=len(w))
        assert np.all(np.diff(idx) > 0), f"{split} table not sorted by word"
        arr = np.zeros(len(words), dtype=np.int64)
        arr[idx] = c
        out[split], out[f"{split}_idx"] = arr, idx
    out["train_items"] = list(zip(tables["train"][0], tables["train"][1].tolist()))
    t = pq.read_table(d / "test_docs.parquet")
    docs, row = np.unique(t.column("doc_id").to_numpy(), return_inverse=True)
    tpos = {w: i for i, w in enumerate(tables["test"][0])}
    col = np.fromiter((tpos[x] for x in t.column("word").to_pylist()), dtype=np.int64, count=t.num_rows)
    out["docmatrix"] = sparse.csr_matrix((t.column("count").to_numpy().astype(np.float64), (row, col)),
                                         shape=(len(docs), len(tpos)))
    assert np.array_equal(np.asarray(out["docmatrix"].sum(axis=0)).ravel(), tables["test"][1])
    _DATA[key] = out
    return out


def _wmean(x: np.ndarray, w: np.ndarray) -> float | None:
    total = w.sum()
    return float(np.dot(x, w) / total) if total > 0 else None


def _mean(x: np.ndarray) -> float | None:
    return float(x.mean()) if len(x) else None


def _corr(fn, x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    r = float(fn(x, y)[0])
    return r if math.isfinite(r) else None


def evaluate(data: dict, seqs: list, V: int, lone_id: int | None, K: int, base: dict, flags: dict,
             keep_wb_words: bool = False) -> tuple[list[dict], dict]:
    """Rows and arrays of one condition: orders 1..K, Kneser-Ney (tuned on dev) and Witten-Bell."""
    ti, dev = data["test_idx"], data["dev"]
    test = data["test"][ti].astype(np.float64)
    seen = data["train"][ti] > 0
    lone = np.fromiter((lone_id is not None and lone_id in seqs[i] for i in ti), dtype=bool, count=len(ti))
    npieces = np.fromiter((len(seqs[i]) for i in ti), dtype=np.int16, count=len(ti))
    single = npieces == 1
    seg = dict(lone_share_token=_wmean(lone, test), lone_share_type=_mean(lone),
               single_piece_share_token=_wmean(single, test), single_piece_share_type=_mean(single),
               pieces_per_word_token=_wmean(npieces, test), pieces_per_word_type=_mean(npieces))
    frequent = test >= 5
    logc = np.log2(test)
    orders = list(range(1, K + 1))
    m = NGram(seqs, V, data["train"], K)
    wb = m.wb_logprobs(orders)
    rows, lps = [], {s: [] for s in SMOOTHERS}
    for n in orders:
        D = m.tune_kn(n, dev)["D"]
        S = m.S(n)
        for smoother, lp_all, d in (("KN", m.kn_logprobs(n, D), D.tolist()), ("WB", wb[n], None)):
            lp = lp_all[ti]
            assert np.all(np.isfinite(lp)), f"non-finite test log2 P ({smoother}, order {n})"
            lps[smoother].append(lp_all)
            row = dict(base, V_actual=V, order=n, smoother=smoother, S=S,
                       ce_test=_wmean(-lp, test), ce_dev=_wmean(-lp_all[data["dev_idx"]], dev[data["dev_idx"]]),
                       ce_seen=_wmean(-lp[seen], test[seen]), ce_unseen=_wmean(-lp[~seen], test[~seen]),
                       ce_unseen_type=_mean(-lp[~seen]), ce_type=_mean(-lp), **seg)
            for name, sel in (("seen", seen & frequent), ("unseen", ~seen & frequent)):
                row[f"pearson_{name}"] = _corr(stats.pearsonr, lp[sel], logc[sel])
                row[f"spearman_{name}"] = _corr(stats.spearmanr, lp[sel], logc[sel])
            row.update(D=d, flags=flags)
            rows.append(row)
    c = base["condition"]
    kn = np.stack([x[ti] for x in lps["KN"]])
    wbt = np.stack([x[ti] for x in lps["WB"]])
    arrays = {f"{c}__lp_kn": kn.astype(np.float32),
              f"{c}__doc_kn": np.asarray(data["docmatrix"] @ (-kn.T)).T,
              f"{c}__doc_wb": np.asarray(data["docmatrix"] @ (-wbt.T)).T,
              f"{c}__lone": lone, f"{c}__npieces": npieces}
    if keep_wb_words:
        arrays[f"{c}__lp_wb"] = wbt.astype(np.float32)
        arrays[f"{c}__lp_wb_train"] = np.stack([x[data["train_idx"]] for x in lps["WB"]]).astype(np.float32)
    return rows, arrays


def make_uid(u: dict) -> str:
    if u["encoding"] in CHARS:
        return f"{u['corpus']}_r{u['rep']}_{u['encoding']}"
    return f"{u['corpus']}_r{u['rep']}_{u['encoding']}_{u['tokenizer']}_V{u['V']}"


def parse_uid(uid: str) -> dict:
    m = re.fullmatch(r"([a-z]+)_r(\d+)_(char27|char52)", uid)
    if m:
        return dict(corpus=m[1], rep=int(m[2]), encoding=m[3], tokenizer=None, V=None, variants=[])
    m = re.fullmatch(r"([a-z]+)_r(\d+)_([a-z]+)_([a-z]+)_V(\d+)", uid)
    assert m, f"bad uid {uid}"
    return dict(corpus=m[1], rep=int(m[2]), encoding=m[3], tokenizer=m[4], V=int(m[5]), variants=[])


def compute_unit(cfg: dict, u: dict) -> tuple[list[dict], dict]:
    """All rows and arrays of one unit."""
    data = load_data(cfg["data_dir"], u["corpus"], u["rep"])
    words, enc = data["words"], u["encoding"]
    head = dict(corpus=u["corpus"], rep=u["rep"], encoding=enc)
    if enc in CHARS:
        seqs, V = tok.char_seqs(words, enc)
        base = dict(head, condition="char", V=V)
        return evaluate(data, seqs, V, V - 1 if enc == "char27" else None, cfg["char_orders"], base, {},
                        keep_wb_words=enc == "char27")
    tmp = ROOT / "scratch" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    tk = tok.train(data["train_items"], enc, u["tokenizer"], u["V"], str(tmp / f"{make_uid(u)}_{os.getpid()}"))
    seqs = tok.segment(tk, words)
    flags = dict(tk.flags)
    conditions = [(u["tokenizer"], seqs)]
    if u["variants"]:
        assert enc == "optional" and u["tokenizer"] == "unigram"
        nolone, greedy, info = tok.unigram_variants(tk, words, seqs)
        flags.update(info)
        both = dict(unigram_nolone=nolone, unigram_longest=greedy)
        conditions += [(c, both[c]) for c in u["variants"]]
    rows, arrays = [], {}
    for condition, s in conditions:
        r, a = evaluate(data, s, tk.V_actual, tk.lone_id, 3, dict(head, condition=condition, V=u["V"]), flags)
        rows += r
        arrays.update(a)
    return rows, arrays


def write_unit(units_dir: Path, rows_dir: Path, uid: str, rows: list[dict], arrays: dict) -> None:
    """Atomic writes, npz before jsonl (the jsonl marks the unit as done)."""
    units_dir.mkdir(parents=True, exist_ok=True)
    rows_dir.mkdir(parents=True, exist_ok=True)
    tmp = units_dir / f"{uid}.npz.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, units_dir / f"{uid}.npz")
    tmp = rows_dir / f"{uid}.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    os.replace(tmp, rows_dir / f"{uid}.jsonl")


@functools.lru_cache(maxsize=None)
def _settings_hash(data_dir: str, corpus: str, rep: int, char_orders: str) -> str:
    d = ROOT / data_dir / corpus / f"rep{rep}"
    h = hashlib.sha256()
    for path in (ROOT / "ngram.py", ROOT / "tok.py", d / "train_counts.parquet", d / "dev_counts.parquet",
                 d / "test_counts.parquet", d / "test_docs.parquet"):
        h.update(path.read_bytes())
    h.update(char_orders.encode())
    return h.hexdigest()


def settings_key(cfg: dict, corpus: str, rep: int) -> str:
    """Fingerprint of the code and data a unit depends on; a saved unit is reused only if it matches."""
    return _settings_hash(cfg["data_dir"], corpus, rep, str(cfg["char_orders"]))


def run_unit(cfg: dict, u: dict) -> float:
    """Worker entry point; returns the seconds taken."""
    t0 = time.time()
    key = settings_key(cfg, u["corpus"], u["rep"])
    rows, arrays = compute_unit(cfg, u)
    seconds = round(time.time() - t0, 2)
    for r in rows:
        r["seconds"] = seconds
        r["settings"] = key
    write_unit(ROOT / cfg["units_dir"], ROOT / cfg["rows_dir"], make_uid(u), rows, arrays)
    return seconds


# ---------------------------------------------------------------- queue

def read_rows(cfg: dict, uid: str) -> list[dict]:
    path = ROOT / cfg["rows_dir"] / f"{uid}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def is_done(cfg: dict, u: dict) -> bool:
    need = {"char"} if u["encoding"] in CHARS else {u["tokenizer"], *u["variants"]}
    uid = make_uid(u)  # the per-word arrays must exist too, so a deleted scratch/ is rebuilt
    rows = read_rows(cfg, uid)
    if not (ROOT / cfg["units_dir"] / f"{uid}.npz").exists() or not need <= {r["condition"] for r in rows}:
        return False
    key = settings_key(cfg, u["corpus"], u["rep"])
    return all(r.get("settings") == key for r in rows)


class Driver:
    def __init__(self, cfg: dict, args: argparse.Namespace):
        self.cfg, self.args = cfg, args
        self.pool: ProcessPoolExecutor | None = None
        self.failed: list[str] = []
        self.stopped = False

    def new_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(max_workers=self.cfg["workers"], mp_context=multiprocessing.get_context("spawn"))

    def halt(self) -> bool:
        a = self.args
        if not self.stopped and ((a.deadline and time.time() >= a.deadline) or (a.stop_file and Path(a.stop_file).exists())):
            self.stopped = True
            logger.warning("deadline / stop file reached: no new units are submitted")
        return self.stopped

    def run(self, units: list[dict], label: str) -> bool:
        """Run the units that are not done; True if none was left unsubmitted."""
        # long units first: character models, then unigram and large V
        units = sorted(units, key=lambda u: (u["encoding"] not in CHARS, u["tokenizer"] != "unigram", -(u["V"] or 0)))
        todo = [u for u in units if not is_done(self.cfg, u)]
        logger.info(f"{label}: {len(todo)} units to run, {len(units) - len(todo)} already done")
        if not todo:
            return True
        t0, cpu, running, n_done = time.time(), 0.0, {}, 0
        self.pool = self.pool or self.new_pool()
        while todo or running:
            while todo and len(running) < self.cfg["workers"] and not self.halt():
                u = todo.pop(0)
                running[self.pool.submit(run_unit, self.cfg, u)] = make_uid(u)
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            broken = False
            for fut in done:
                uid = running.pop(fut)
                try:
                    sec = fut.result()
                    cpu += sec
                    n_done += 1
                    logger.info(f"done {uid} in {sec:.1f} s")
                except Exception as exc:  # a failing unit must not stop the others
                    broken |= isinstance(exc, BrokenProcessPool)
                    self.failed.append(uid)
                    logger.opt(exception=exc).error(f"unit {uid} failed")
            if broken:
                self.pool.shutdown(wait=False, cancel_futures=True)
                self.pool = self.new_pool()
        logger.info(f"{label}: {n_done} units, {cpu:.0f} unit-seconds, {time.time() - t0:.0f} s wall")
        return not todo

    # ------------------------------------------------------------ units of a replicate

    def grid(self, corpus: str, mid: dict, condition: str) -> list[int]:
        """Vocabulary sizes of one condition on one corpus."""
        if condition in VARIANTS:
            g = set(self.cfg["fixed_sizes"]) | set(mid.get("extra_fixed_V", []))
        else:
            g = set(self.cfg["grid"])
        g |= set(mid.get("added_V", []))
        if corpus == "gutenberg" and self.args.no_gut_32000:
            g.discard(32000)
        return sorted(g)

    def variants_of(self, corpus: str) -> list[str]:
        return [v for v in VARIANTS
                if not (v == "unigram_longest" and corpus == "gutenberg" and self.args.no_gut_longest)]

    def unit(self, corpus: str, rep: int, enc: str, tk: str, V: int, mid: dict, force_variants: bool = False) -> dict:
        var = []
        if enc == "optional" and tk == "unigram" and (force_variants or V in self.grid(corpus, mid, VARIANTS[0])):
            var = self.variants_of(corpus)
        return dict(corpus=corpus, rep=rep, encoding=enc, tokenizer=tk, V=V, variants=var)

    def rep_units(self, corpus: str, rep: int, mid: dict) -> list[dict]:
        keep = None
        if corpus == "gutenberg" and rep >= 3 and self.args.gut34_bracket_sizes_only:
            keep = self.bracket_sizes(corpus, mid)
        units = []
        for enc in self.cfg["encodings"]:
            for tk in self.cfg["tokenizers"]:
                sizes = set(self.grid(corpus, mid, tk))
                if enc == "optional" and tk == "unigram":
                    sizes |= set(self.grid(corpus, mid, VARIANTS[0]))
                if keep is not None:
                    sizes &= keep.get((enc, tk), set())
                if self.args.only_V:
                    sizes &= set(self.args.only_V)
                units += [self.unit(corpus, rep, enc, tk, V, mid) for V in sorted(sizes)]
        units += [dict(corpus=corpus, rep=rep, encoding=c, tokenizer=None, V=None, variants=[]) for c in CHARS]
        return units

    # ------------------------------------------------------------ rep-level summaries

    def conditions(self, corpus: str) -> list[tuple[str, str, str]]:
        """(encoding, tokenizer, condition) triples."""
        out = [(e, t, t) for e in self.cfg["encodings"] for t in self.cfg["tokenizers"]]
        if "optional" in self.cfg["encodings"] and "unigram" in self.cfg["tokenizers"]:
            out += [("optional", "unigram", v) for v in self.variants_of(corpus)]
        return out

    def points(self, corpus: str, rep: int, enc: str, tk: str, cond: str, sizes: list[int]) -> dict:
        """{(order, smoother): {V: (S, ce_dev, ce_test)}}."""
        out: dict = {}
        for V in sizes:
            uid = make_uid(dict(corpus=corpus, rep=rep, encoding=enc, tokenizer=tk, V=V))
            for r in read_rows(self.cfg, uid):
                if r["condition"] == cond:
                    out.setdefault((r["order"], r["smoother"]), {})[V] = (r["S"], r["ce_dev"], r["ce_test"])
        return out

    def bracket_sizes(self, corpus: str, mid: dict) -> dict | None:
        """{(encoding, tokenizer): sizes that bracket a fixed cell in rep 0}; None if rep 0 is absent."""
        keep: dict = {}
        for enc, tk, cond in self.conditions(corpus):
            grid = self.grid(corpus, mid, cond)
            pts = self.points(corpus, 0, enc, tk, cond, grid)
            for n, B in self.cfg["cells"]:
                for sm in SMOOTHERS:
                    res = interpolate(pts.get((n, sm), {}), B, grid)
                    for r in ([res] + res["others"]) if res else []:
                        keep.setdefault((enc, tk), set()).update((r["V_lo"], r["V_hi"]))
        if not keep:
            logger.warning("no rep0 brackets found; running all sizes")
        return keep or None

    def gap_rows(self, corpus: str, rep: int, mid: dict) -> None:
        """Replace this replicate's G = CE(bpe) - CE(unigram) rows in gap_progress.csv."""
        out = ROOT / self.cfg["out_dir"] / "gap_progress.csv"
        fields = ["corpus", "rep", "encoding", "order", "B", "smoother", "ce_bpe", "ce_unigram", "G"]
        rows = []
        if out.exists():
            with open(out, newline="") as fh:
                rows = [r for r in csv.DictReader(fh) if not (r["corpus"] == corpus and r["rep"] == str(rep))]
        for enc in self.cfg["encodings"]:
            ce = {}
            for tk in ("bpe", "unigram"):
                grid = self.grid(corpus, mid, tk)
                pts = self.points(corpus, rep, enc, tk, tk, grid)
                for n, B in self.cfg["cells"]:
                    for sm in SMOOTHERS:
                        res = interpolate(pts.get((n, sm), {}), B, grid)
                        ce[tk, n, B, sm] = res["ce_test"] if res else None
            for n, B in self.cfg["cells"]:
                for sm in SMOOTHERS:
                    b, u = ce["bpe", n, B, sm], ce["unigram", n, B, sm]
                    g = None if b is None or u is None else b - u
                    rows.append(dict(corpus=corpus, rep=rep, encoding=enc, order=n, B=B, smoother=sm,
                                     ce_bpe=b, ce_unigram=u, G=g))
                    if sm == "KN":
                        logger.info(f"gap {corpus} r{rep} {enc} ({n},{B}): " + ("unattainable" if g is None else f"G={g:+.4f}"))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fields)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, out)

    def run_rep(self, corpus: str, rep: int, mid: dict) -> bool:
        complete = self.run(self.rep_units(corpus, rep, mid), f"{corpus} rep{rep}")
        if complete and not self.args.only_V:
            self.gap_rows(corpus, rep, mid)
        return complete

    # ------------------------------------------------------------ midpoint check

    def midpoint(self, corpus: str) -> dict | None:
        """Plan section 8 on rep 0; returns the midpoint record, or None if interrupted."""
        path = ROOT / self.cfg["out_dir"] / f"midpoint_{corpus}.json"
        if path.exists():
            logger.info(f"reusing {path.name}")
            return json.loads(path.read_text())
        mid = dict(added_V=[], extra_fixed_V=[])
        cells = self.cfg["cells"]
        # a fixed-vocabulary condition that stays below a cell also runs at 32000
        if 32000 in self.grid(corpus, mid, "unigram"):
            for enc, tk, cond in self.conditions(corpus):
                if cond not in VARIANTS:
                    continue
                grid = self.grid(corpus, mid, cond)
                pts = self.points(corpus, 0, enc, tk, cond, grid)
                for n, B in cells:
                    p = pts.get((n, "KN"), {})
                    if p and interpolate(p, B, grid) is None and max(v[0] for v in p.values()) < B:
                        mid["extra_fixed_V"] = [32000]
        if mid["extra_fixed_V"]:
            logger.info("a fixed-vocabulary condition does not bracket a cell: adding 32000")
            if not self.run([self.unit(corpus, 0, "optional", "unigram", 32000, mid, True)], f"{corpus} extra 32000"):
                return None
        todo, units = [], {}
        for enc, tk, cond in self.conditions(corpus):
            grid = self.grid(corpus, mid, cond)
            pts = self.points(corpus, 0, enc, tk, cond, grid)
            for n, B in cells:
                p = pts.get((n, "KN"), {})
                res = interpolate(p, B, grid)
                if res is None:
                    logger.info(f"midpoint {corpus}: ({n},{B}) {enc} {cond} unattainable")
                    continue
                V_mid = round(math.sqrt(res["V_lo"] * res["V_hi"]))
                todo.append((n, B, enc, tk, cond, res, p, V_mid))
                u = self.unit(corpus, 0, enc, tk, V_mid, mid, cond in VARIANTS)
                if u["variants"] or make_uid(u) not in units:
                    units[make_uid(u)] = u
        if not self.run(list(units.values()), f"{corpus} midpoint units"):
            return None
        checks, added = [], set()
        for n, B, enc, tk, cond, res, p, V_mid in todo:
            direct = self.points(corpus, 0, enc, tk, cond, [V_mid]).get((n, "KN"), {}).get(V_mid)
            if direct is None:
                logger.error(f"midpoint unit missing: {enc} {cond} V={V_mid}")
                continue
            S_mid, dev_mid, test_mid = direct
            lo, hi = p[res["V_lo"]], p[res["V_hi"]]
            a = 0.0 if lo[0] == hi[0] else (math.log(S_mid) - math.log(lo[0])) / (math.log(hi[0]) - math.log(lo[0]))
            dev_i = (1 - a) * lo[1] + a * hi[1]
            d_dev, d_test = dev_mid - dev_i, test_mid - ((1 - a) * lo[2] + a * hi[2])
            checks.append({"order": n, "B": B, "encoding": enc, "condition": cond, "V_lo": res["V_lo"],
                           "V_hi": res["V_hi"], "V_mid": V_mid, "S_mid": S_mid, "ce_dev_direct": dev_mid,
                           "ce_dev_interp": dev_i, "d_dev": d_dev, "d_test": d_test, "within_0.01": abs(d_dev) <= 0.01})
            if abs(d_dev) > 0.01:
                added.add(V_mid)
        rec = dict(corpus=corpus, rep=0, checks=checks,
                   max_abs_d_dev=max((abs(c["d_dev"]) for c in checks), default=None),
                   added_V=sorted(added), extra_fixed_V=mid["extra_fixed_V"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, path)
        logger.info(f"midpoint {corpus}: {len(checks)} checks, max |d_dev| {rec['max_abs_d_dev']}, added_V {rec['added_V']}")
        return rec

    # ------------------------------------------------------------ whole grid

    def main(self) -> None:
        a = self.args
        for corpus in self.cfg["corpora"]:
            if a.only_corpus and corpus != a.only_corpus:
                continue
            reps = [r for r in self.cfg["reps"][corpus] if a.only_rep is None or r == a.only_rep]
            if corpus == "gutenberg" and a.gut_reps is not None:
                reps = [r for r in reps if r < a.gut_reps]
            mid_path = ROOT / self.cfg["out_dir"] / f"midpoint_{corpus}.json"
            mid = json.loads(mid_path.read_text()) if mid_path.exists() else dict(added_V=[], extra_fixed_V=[])
            for rep in reps:
                if self.halt() or not self.run_rep(corpus, rep, mid):
                    break
                if rep == 0 and not a.only_V:
                    new = self.midpoint(corpus)
                    if new is None:
                        break
                    mid = new
                    if not self.run_rep(corpus, 0, mid):  # added sizes on rep 0
                        break
        if self.pool:
            self.pool.shutdown()
        logger.info(f"driver end; stopped={self.stopped}; failed units: {self.failed}")


def verify(cfg: dict, uid: str) -> bool:
    """Recompute one unit in this process and compare it exactly with the stored one."""
    u = parse_uid(uid)
    old_rows = read_rows(cfg, uid)
    assert old_rows, f"no rows for {uid}"
    u["variants"] = [v for v in VARIANTS if any(r["condition"] == v for r in old_rows)]
    rows, arrays = compute_unit(cfg, u)
    vdir = ROOT / "scratch" / "verify" / cfg["name"]
    for r in rows:
        r["seconds"] = 0.0
    write_unit(vdir / "units", vdir / "rows", uid, rows, arrays)
    new_rows = [json.loads(line) for line in (vdir / "rows" / f"{uid}.jsonl").read_text().splitlines()]
    strip = lambda rs: [{k: v for k, v in r.items() if k not in ("seconds", "settings")} for r in rs]
    bad_rows = sum(a != b for a, b in zip(strip(old_rows), strip(new_rows))) + abs(len(old_rows) - len(new_rows))
    key = settings_key(cfg, u["corpus"], u["rep"])
    settings_match = all(r.get("settings") == key for r in old_rows)
    with np.load(ROOT / cfg["units_dir"] / f"{uid}.npz") as old:
        bad_arrays = sorted(set(old.files) ^ set(arrays))
        bad_arrays += [k for k in old.files if k in arrays and
                       (old[k].dtype != arrays[k].dtype or not np.array_equal(old[k], arrays[k]))]
    rec = dict(uid=uid, n_rows=len(new_rows), n_rows_differing=bad_rows, n_arrays=len(arrays),
               arrays_differing=bad_arrays, settings_match=settings_match,
               identical=bad_rows == 0 and not bad_arrays and settings_match)
    path = ROOT / cfg["out_dir"] / "determinism.json"
    path.write_text(json.dumps(rec, indent=1))
    logger.info(f"determinism: {rec}")
    return rec["identical"]


@logger.catch(reraise=True)
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--deadline", type=float, help="unix epoch after which no new unit is submitted")
    p.add_argument("--stop-file")
    p.add_argument("--gut-reps", type=int)
    p.add_argument("--gut34-bracket-sizes-only", action="store_true")
    p.add_argument("--no-gut-32000", action="store_true")
    p.add_argument("--no-gut-longest", action="store_true")
    p.add_argument("--verify", metavar="UID")
    p.add_argument("--only-V", type=lambda s: [int(x) for x in s.split(",")], help="only these sizes (no midpoint)")
    p.add_argument("--only-corpus")
    p.add_argument("--only-rep", type=int)
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    (ROOT / "logs").mkdir(exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} | {level:<7} | {message}")
    logger.add(ROOT / "logs" / f"run_units_{cfg['name']}.log", format="{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {message}")
    logger.info(f"start {sys.argv[1:]}")
    if args.verify:
        sys.exit(0 if verify(cfg, args.verify) else 1)
    Driver(cfg, args).main()


if __name__ == "__main__":
    main()
