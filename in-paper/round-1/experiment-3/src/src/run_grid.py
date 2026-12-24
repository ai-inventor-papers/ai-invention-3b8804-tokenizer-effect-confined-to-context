"""Grid execution: passes A (native, Viterbi, char), B (longest), C/D (marginal scoring, orders 1-2 / 3)."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import symbols  # noqa: E402
import tok  # noqa: E402

CODE_VERSION = "grid-1"
EM_ITERS = 30
MAX_LEN = 60
DEFAULT_V = [150, 250, 400, 700, 1200, 2000, 3500, 6000]
BOUNDS = np.array([1.0, 2.0, 3.0])


def dump(obj) -> str:
    return json.dumps(obj, default=lambda o: o.tolist())


def settings_id(n_samples: int) -> str:
    return hashlib.sha256(f"{n_samples}|{EM_ITERS}|{CODE_VERSION}".encode()).hexdigest()[:12]


def setup_log(name: str):
    logger.remove()
    fmt = "{time:HH:mm:ss} | {level} | {process} | {message}"
    logger.add(sys.stdout, format=fmt)
    (ROOT / "logs").mkdir(exist_ok=True)
    logger.add(ROOT / f"logs/run_grid_{name}.log", format=fmt)


@contextmanager
def timed(sec: dict, key: str):
    t = time.time()
    yield
    sec[key] = round(sec.get(key, 0.0) + time.time() - t, 3)


def subset(ids, off, mask):
    lens = np.diff(off)
    out = np.zeros(int(mask.sum()) + 1, np.int64)
    np.cumsum(lens[mask], out=out[1:])
    return ids[np.repeat(mask, lens)], out


def read_rows(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning(f"ignoring truncated row in {path}")
    return rows


def append(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = dump(row) + "\n"
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                text = "\n" + text
    with open(path, "a") as f:
        f.write(text)
        f.flush()


class Unit:
    def __init__(self, corpus: str, rep: int):
        self.corpus, self.rep = corpus, rep
        df = pd.read_parquet(ROOT / f"data/doc_counts/{corpus}_r{rep}.parquet")
        self.words = np.array(sorted(df["word"].unique()), dtype=object)
        col = pd.Categorical(df["word"], categories=self.words).codes.astype(np.int64)
        split, count = df["split"].to_numpy(), df["count"].to_numpy(np.int64)
        tot = {}
        for s in ("train", "dev", "test"):
            a = np.zeros(len(self.words), np.int64)
            np.add.at(a, col[split == s], count[split == s])
            tot[s] = a
        self.ctr, self.cdev, self.cte = tot["train"], tot["dev"], tot["test"]
        m = split == "test"
        self.doc_ids, row = np.unique(df["doc_id"].to_numpy(np.int64)[m], return_inverse=True)
        self.M = sparse.csr_matrix((count[m], (row, col[m])), shape=(len(self.doc_ids), len(self.words)))
        self.doc_words = np.asarray(self.M.sum(axis=1)).ravel()
        self.words = self.words.tolist()
        self.strings = [w + "$" for w in self.words]
        self.lengths = np.array([len(s) for s in self.strings], np.int64)
        self.train_words = [w for w, c in zip(self.words, self.ctr) if c > 0]
        self.train_counts = self.ctr[self.ctr > 0]
        self.train_strings = [w + "$" for w in self.train_words]

    def ce(self, lp, weights) -> float:
        return float(-(weights @ np.where(weights > 0, lp, 0.0)) / weights.sum())


def get_vocab(unit: Unit, kind: str, V: int, vocabdir: Path, sec: dict):
    prefix = vocabdir / f"{unit.corpus}_r{unit.rep}" / f"{kind}_V{V}"
    with timed(sec, "vocab_training"):
        if Path(f"{prefix}.model").exists():
            return tok.load_vocab(str(prefix), kind)
        return tok.train_vocab(unit.train_words, unit.train_counts, kind, V, str(prefix))


class Segmenter:
    """One (vocabulary, rule): segmentation of the union words plus a cache for sampled strings."""

    def __init__(self, unit: Unit, rule: str, vocab, sec: dict):
        self.unit, self.rule, self.vocab = unit, rule, vocab
        self.cache: dict[str, bytes] = {}
        self.logp = None
        with timed(sec, "segmentation"):
            if rule == "viterbi":
                path = Path(vocab.prefix + ".logp.npy")
                if path.exists():
                    self.logp = np.load(path)
                else:
                    self.logp, hist = tok.fit_viterbi_probs(vocab, unit.train_strings, unit.train_counts, EM_ITERS)
                    np.save(path, self.logp)
                    logger.info(f"EM {path.name}: {len(hist)} iterations, loglik {hist[-1]:.1f}")
            self.ids, self.off = self(unit.strings)

    def __call__(self, strings):
        if self.rule == "char":
            flat, off = symbols.encode_strings(strings)
            return flat, off
        if self.rule == "native":
            return tok.segment_native(self.vocab, strings)
        if self.rule == "longest":
            return tok.segment_longest(self.vocab, strings)
        return tok.segment_viterbi(self.vocab, strings, self.logp)

    def stats(self, native) -> dict:
        u = self.unit
        n_pieces = np.diff(self.off)
        total = u.cte.sum()
        out = {f"share_le{k}": float(u.cte[n_pieces <= k].sum() / total) for k in (1, 2, 3)}
        out["pieces_per_token"] = float(u.cte @ n_pieces / total)
        if native is not None:
            nids, noff = native
            same = n_pieces == np.diff(noff)
            a, ao = subset(self.ids, self.off, same)
            b, _ = subset(nids, noff, same)
            if a.size:
                bad = np.add.reduceat((a != b).astype(np.int64), ao[:-1]) > 0
                same[np.flatnonzero(same)[bad]] = False
            out["share_diff_from_native"] = float(u.cte[~same].sum() / total)
        return out


class CharVocab:
    kind, V = "char", len(symbols.SYMBOLS)
    pieces = list(symbols.SYMBOLS)
    end_mask = np.array([p == "$" for p in pieces])


def sampled_mass(model, seg: Segmenter, discounts, seed: int, n_samples: int):
    end_mask, pieces = seg.vocab.end_mask, seg.vocab.pieces
    ids, off, capped = model.sample(n_samples, end_mask, discounts, seed, max_len=MAX_LEN)
    ids = np.asarray(ids, np.int32)
    flat, offs = ids.tolist(), off.tolist()
    strings = [None if c else "".join([pieces[t] for t in flat[offs[i]:offs[i + 1]]])
               for i, c in enumerate(capped.tolist())]
    new = list({s for s in strings if s is not None and s not in seg.cache})
    if new:
        sids, soff = seg(new)
        sids = np.asarray(sids, np.int32)
        so = soff.tolist()
        for i, s in enumerate(new):
            seg.cache[s] = sids[so[i]:so[i + 1]].tobytes()
    hits = sum(s is not None and seg.cache[s] == ids[offs[i]:offs[i + 1]].tobytes()
               for i, s in enumerate(strings))
    C = hits / n_samples
    return C, float(np.sqrt(C * (1 - C) / n_samples)), int(capped.sum())


def load_pair_test(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def grid_condition(unit: Unit, seg: Segmenter, condition: str, V_req: int, orders, smoothings, ctx: dict,
                   native, sec_vocab: dict, out: Path, done: set):
    import ngram
    vocab = seg.vocab
    stats = None
    A = A1 = None
    for n in orders:
        todo = [s for s in smoothings if (condition, V_req, n, s) not in done]
        if not todo:
            continue
        stats = stats or seg.stats(native)
        sec = dict(sec_vocab)
        with timed(sec, "model_build"):
            model = ngram.NGramModel(vocab.V, n, seg.ids, seg.off, unit.ctr)
        for smoothing in todo:
            s = dict(sec)
            discounts, tuned = None, {}
            if smoothing == "kn":
                with timed(s, "tuning"):
                    dmask = unit.cdev > 0
                    dids, doff = subset(seg.ids, seg.off, dmask)
                    tuned = model.tune(dids, doff, unit.cdev[dmask])
                discounts = np.asarray(tuned["discounts"])
            with timed(s, "scoring"):
                lp = model.log2prob_words(seg.ids, seg.off, discounts, smoothing)
            ce = unit.ce(lp, unit.cte)
            C = se = method = n_capped = check = None
            if smoothing == "kn":
                with timed(s, "canonical_mass"):
                    if condition == "char":
                        C, se, method = 1.0, 0.0, "unique_segmentation"
                    else:
                        seed = zlib.crc32(f"{unit.corpus}|{unit.rep}|{condition}|{V_req}|{n}".encode()) & 0x7FFFFFFF
                        if condition == "bpe_native" and n <= 2 and V_req <= 2000 and ctx["exact"]:
                            if A is None:
                                A, A1 = tok.bpe_pair_matrix(vocab)
                            C = float(ngram.exact_canonical_mass(model, discounts, vocab.end_mask, A, A1))
                            se, method, n_capped = 0.0, "exact", 0
                            if (unit.corpus, unit.rep) == ("wikitext", 0) and V_req in (400, 2000):
                                cs, ses, _ = sampled_mass(model, seg, discounts, seed, 100_000)
                                check = {"C_exact": C, "C_sampled": cs, "se": ses,
                                         "abs_diff_over_se": abs(C - cs) / max(ses, 1e-12),
                                         "pass": abs(C - cs) <= 3 * max(ses, 1e-12)}
                                res = load_pair_test(ctx["pair_path"])
                                res.setdefault("exact_vs_sampled", {})[f"V{V_req}_n{n}"] = check
                                ctx["pair_path"].write_text(json.dumps(res, indent=1))
                        else:
                            C, se, n_capped = sampled_mass(model, seg, discounts, seed, ctx["n_samples"])
                            method = "sampled"
            ce_test_len = float(unit.cte @ unit.lengths / unit.cte.sum())
            row = {"type": "grid", "corpus": unit.corpus, "rep": unit.rep, "smoothing": smoothing,
                   "condition": condition, "V": vocab.V, "V_req": V_req, "n": n, "S": int(model.S), "CE": ce,
                   "CE_dev": unit.ce(lp, unit.cdev), "bits_per_char": ce / ce_test_len, "C": C, "se_C": se,
                   "C_method": method, "n_capped": n_capped,
                   "CE_canonical": None if C is None else (ce + float(np.log2(C)) if C > 0 else None),
                   "discounts": discounts, "n_evals": tuned.get("n_evals"),
                   "ce_dev_start": tuned.get("ce_dev_start"), "on_bound": tuned.get("on_bound"),
                   "optimiser": tuned.get("optimiser"), "seg_stats": stats, "doc_ids": unit.doc_ids,
                   "doc_loss": np.round(unit.M @ np.where(unit.cte > 0, -lp, 0.0), 6),
                   "doc_words": unit.doc_words, "settings_id": ctx["sid"], "code_version": CODE_VERSION,
                   "seconds": s}
            append(out, row)
            logger.info(f"{unit.corpus}:{unit.rep} {condition} V={V_req} n={n} {smoothing} S={row['S']} "
                        f"CE={ce:.4f} C={C} seconds={s}")


def reference_cells(unit: Unit, ctx: dict):
    import ngram
    outdir = ctx["outdir"]
    path = (outdir.parent if outdir == ROOT / "results/raw" else outdir) / "reference_cells.json"
    if path.exists() and json.loads(path.read_text()).get("settings_id") == ctx["sid"]:
        return
    cells, sec = [], {}
    for kind in ("bpe", "unigram"):
        vocab = get_vocab(unit, kind, 1000, ctx["vocabdir"], sec)
        seg = Segmenter(unit, "native", vocab, sec)
        for n in (1, 2, 3):
            model = ngram.NGramModel(vocab.V, n, seg.ids, seg.off, unit.ctr)
            lp = model.log2prob_words(seg.ids, seg.off, None, "wb")
            cells.append({"condition": f"{kind}_native", "V": vocab.V, "n": n, "smoothing": "wb",
                          "S": int(model.S), "CE": round(unit.ce(lp, unit.cte), 10)})
    hashes = json.loads((ROOT / "data/train_hashes.json").read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"corpus": unit.corpus, "rep": unit.rep, "settings_id": ctx["sid"],
                                "train_hash": hashes[f"{unit.corpus}_r{unit.rep}"], "cells": cells}, indent=1))
    logger.info(f"reference cells written to {path}")


def run_ab(unit: Unit, ctx: dict, out: Path, done: set):
    passname = ctx["pass"]
    if passname == "A" and (unit.corpus, unit.rep) == ("wikitext", 0):
        reference_cells(unit, ctx)
    rules = ("native", "viterbi") if passname == "A" else ("longest",)
    for kind in ("bpe", "unigram"):
        for V in ctx["V"]:
            need = {r: [(f"{kind}_{r}", V, n, s) for n in ctx["orders"] for s in ("kn", "wb")] for r in rules}
            if all(k in done for keys in need.values() for k in keys):
                continue
            sec: dict = {}
            vocab = get_vocab(unit, kind, V, ctx["vocabdir"], sec)
            native = Segmenter(unit, "native", vocab, sec)
            for rule in rules:
                if all(k in done for k in need[rule]):
                    continue
                s = dict(sec)
                seg = native if rule == "native" else Segmenter(unit, rule, vocab, s)
                grid_condition(unit, seg, f"{kind}_{rule}", V, ctx["orders"], ("kn", "wb"), ctx,
                               (native.ids, native.off), s, out, done)
    if passname == "A":
        sec = {}
        seg = Segmenter(unit, "char", CharVocab(), sec)
        grid_condition(unit, seg, "char", CharVocab.V, range(1, 8), ("kn", "wb"), ctx, None, sec, out, done)


def run_marginal(unit: Unit, ctx: dict, out: Path, done: set):
    import ngram
    orders = [n for n in ctx["orders"] if n in ((1, 2) if ctx["pass"] == "C" else (3,))]
    a_path = ctx["outdir"] / f"A_{unit.corpus}_r{unit.rep}.jsonl"
    disc = {}
    for r in read_rows(a_path):
        if r.get("type") == "grid" and r["smoothing"] == "kn" and r.get("code_version") == CODE_VERSION:
            disc[(r["condition"], r["V_req"], r["n"])] = np.asarray(r["discounts"])
    need = (unit.cte > 0) | (unit.cdev > 0)
    strings = [s for s, k in zip(unit.strings, need) if k]
    sens = ctx["pass"] == "C" and (unit.corpus, unit.rep) == ("wikitext", 0) and 1200 in ctx["V"] and 2 in orders
    sens_path = ctx["outdir"] / "pall_sensitivity.json"
    sens_res: dict = {}
    for kind in ("bpe", "unigram"):
        cond = f"{kind}_native"
        for V in ctx["V"]:
            todo = [n for n in orders if (cond, V, n) not in done]
            do_sens = sens and V == 1200 and not sens_path.exists()
            if not todo and not do_sens:
                continue
            sec: dict = {}
            vocab = get_vocab(unit, kind, V, ctx["vocabdir"], sec)
            seg = Segmenter(unit, "native", vocab, sec)

            def p_all(model, d):
                full = np.zeros(len(unit.words))
                p = ngram.marginal_prob_words(model, strings, vocab.trie_child, vocab.trie_piece, d)
                assert np.all(p > 0)
                full[need] = np.log2(p)
                return full

            for n in sorted(set(todo) | ({2} if do_sens else set())):
                if (cond, V, n) not in disc:
                    raise RuntimeError(f"no pass-A discounts for {cond} V={V} n={n} in {a_path}")
                d, s = disc[(cond, V, n)], dict(sec)
                with timed(s, "model_build"):
                    model = ngram.NGramModel(vocab.V, n, seg.ids, seg.off, unit.ctr)
                if n in todo:
                    with timed(s, "marginal"):
                        lpa = p_all(model, d)
                    lp = model.log2prob_words(seg.ids, seg.off, d, "kn")
                    assert np.all(np.exp2(lpa[need]) >= np.exp2(lp[need]) * (1 - 1e-12)), "P_all < P_canonical"
                    row = {"type": "marginal", "corpus": unit.corpus, "rep": unit.rep, "condition": cond,
                           "V": vocab.V, "V_req": V, "n": n, "CE_all": unit.ce(lpa, unit.cte),
                           "CE_all_dev": unit.ce(lpa, unit.cdev),
                           "min_gain_bits": float((lpa[need] - lp[need]).min()), "doc_ids": unit.doc_ids,
                           "doc_loss_all": np.round(unit.M @ -lpa, 6), "doc_words": unit.doc_words,
                           "settings_id": ctx["sid"], "code_version": CODE_VERSION, "seconds": s}
                    append(out, row)
                    logger.info(f"{unit.corpus}:{unit.rep} {cond} V={V} n={n} CE_all={row['CE_all']:.4f} "
                                f"seconds={s}")
                if do_sens and n == 2:
                    sens_res[kind] = {str(f): unit.ce(p_all(model, np.clip(d * f, 1e-6, BOUNDS)), unit.cdev)
                                      for f in (0.5, 0.75, 1.0, 1.25, 1.5)}
    if len(sens_res) == 2:
        b, u = sens_res["bpe"], sens_res["unigram"]
        base = b["1.0"] - u["1.0"]
        change = max(abs(min(b.values()) - u["1.0"] - base), abs(b["1.0"] - min(u.values()) - base))
        sens_path.write_text(json.dumps({"V": 1200, "n": 2, "CE_all_dev": sens_res, "max_abs_change_G": change,
                                         "flag": change > 0.005}, indent=1))


def run_unit(corpus: str, rep: int, ctx: dict) -> str:
    setup_log(ctx["pass"])
    try:
        t = time.time()
        unit = Unit(corpus, rep)
        out = ctx["outdir"] / f"{ctx['pass']}_{corpus}_r{rep}.jsonl"
        rows = [r for r in read_rows(out) if r.get("settings_id") == ctx["sid"]]
        logger.info(f"unit {corpus}:{rep} pass {ctx['pass']}: {len(unit.words)} words, {len(rows)} rows present")
        if ctx["pass"] in "AB":
            run_ab(unit, ctx, out, {(r["condition"], r["V_req"], r["n"], r["smoothing"]) for r in rows})
        else:
            run_marginal(unit, ctx, out, {(r["condition"], r["V_req"], r["n"]) for r in rows})
        logger.info(f"unit {corpus}:{rep} done in {time.time() - t:.1f}s")
        return f"{corpus}:{rep}"
    except Exception:
        logger.error(f"unit {corpus}:{rep} failed\n{traceback.format_exc()}")
        raise


def run_pair_test(ctx: dict) -> bool:
    import ngram
    path = ctx["pair_path"]
    res = load_pair_test(path)
    if res.get("code_version") == CODE_VERSION:
        return res["passed"]
    unit = Unit("wikitext", 0)
    res = {"code_version": CODE_VERSION, "sizes": {}}
    for V in (400, 2000):
        sec: dict = {}
        vocab = get_vocab(unit, "bpe", V, ctx["vocabdir"], sec)
        seg = Segmenter(unit, "native", vocab, sec)
        model = ngram.NGramModel(vocab.V, 1, seg.ids, seg.off, unit.ctr)
        with timed(sec, "pair_test"):
            A, A1 = tok.bpe_pair_matrix(vocab)
            r = tok.pair_test(vocab, A, A1, model.unigram_probs(model.default_discounts()))
        r["seconds"] = sec
        res["sizes"][str(V)] = r
        logger.info(f"pair test V={V}: {r}")
    res["passed"] = all(r["a_failures"] == 0 and r["b_disagreements"] == 0 for r in res["sizes"].values())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res["passed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="passname", required=True, choices=list("ABCD"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--units", default=None)
    ap.add_argument("--V", default=",".join(map(str, DEFAULT_V)))
    ap.add_argument("--orders", default="1,2,3")
    ap.add_argument("--outdir", default="results/raw")
    ap.add_argument("--vocabdir", default="results/vocabs")
    ap.add_argument("--n-samples", type=int, default=100_000)
    a = ap.parse_args()
    setup_log(a.passname)

    frozen, sha = ROOT / "results/predictions_frozen.md", ROOT / "results/predictions_frozen.sha256"
    if not (frozen.exists() and sha.exists()
            and hashlib.sha256(frozen.read_bytes()).hexdigest() == sha.read_text().split()[0]):
        logger.error("predictions_frozen.md is missing or its sha256 does not match; refusing to run")
        sys.exit(2)

    if a.units:
        units = [(c, int(r)) for c, r in (u.split(":") for u in a.units.split(","))]
    else:
        units = [(c, r) for r in range(5) for c in ("wikitext", "gutenberg")]
    outdir = (ROOT / a.outdir).resolve()
    ctx = {"pass": a.passname, "V": [int(x) for x in a.V.split(",")],
           "orders": [int(x) for x in a.orders.split(",")], "outdir": outdir,
           "vocabdir": (ROOT / a.vocabdir).resolve(), "n_samples": a.n_samples, "sid": settings_id(a.n_samples),
           "pair_path": ROOT / "results/pair_test.json" if outdir == ROOT / "results/raw" else outdir / "pair_test.json"}
    outdir.mkdir(parents=True, exist_ok=True)
    ctx["exact"] = run_pair_test(ctx) if a.passname == "A" else False

    # pass D: replicates 0-2 of both corpora are submitted first (the default order already does this)
    failed = []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(run_unit, c, r, ctx): f"{c}:{r}" for c, r in units}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception:
                logger.error(f"unit {futures[fut]} failed:\n{traceback.format_exc()}")
                failed.append(futures[fut])
    if failed:
        logger.error(f"failed units: {failed}")
        sys.exit(1)
    logger.info(f"pass {a.passname} complete: {len(units)} units")


if __name__ == "__main__":
    main()
