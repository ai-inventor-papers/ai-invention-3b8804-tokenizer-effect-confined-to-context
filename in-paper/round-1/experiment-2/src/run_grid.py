"""Grid of subword n-gram models on the withholding sets.

A unit is (corpus, replicate, V, weighting) with both tokenizers (bpe, unigram), or
(corpus, replicate, 'char', weighting). Each unit is written atomically to one npz file; a unit whose
file exists with matching settings is skipped.

    .venv/bin/python run_grid.py [--outdir scratch/units] [--corpora ...] [--reps ...] [--vs ...]
                                 [--weightings token type] [--workers 2] [--only-char | --no-char]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece as spm
from loguru import logger

import ngram
import tokenizers as tk

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPM_DIR = ROOT / "scratch" / "spm"
FROZEN = ROOT / "frozen_predictions_2026-12-23.json"
CODE_VERSION = "g1"
MAXFUN = 150
NMAX = {"sub": 5, "char": 7}
CORPORA = ["wikitext", "gutenberg"]
VS_FIRST = [150, 220, 330, 500, 750, 1000, 1500, 2200]
VS_SECOND = [3300, 100, 5000, 8000, 12000]


def unit_path(outdir: Path, u: dict) -> Path:
    tag = "char" if u["V"] == "char" else f"V{u['V']}"
    return outdir / f"{u['corpus']}_r{u['r']}_{u['weighting']}_{tag}.npz"


def unit_settings(u: dict, frozen_sha: str) -> dict:
    return {
        "corpus": u["corpus"], "r": u["r"], "V": u["V"], "weighting": u["weighting"],
        "sp_options": None if u["V"] == "char" else tk.SP_OPTIONS,
        "sentencepiece": spm.__version__, "maxfun": MAXFUN,
        "nmax": NMAX["char" if u["V"] == "char" else "sub"],
        "code_version": CODE_VERSION, "frozen_sha256": frozen_sha,
    }


def is_done(path: Path, settings: dict) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        return all(k in meta and meta[k] == v for k, v in settings.items())
    except Exception as e:  # unreadable file: recompute
        logger.warning(f"cannot read {path.name} ({type(e).__name__}: {e}); recomputing")
        return False


@lru_cache(maxsize=2)
def load_sets(corpus: str, r: int):
    df = pd.read_parquet(DATA / f"sets_{corpus}_r{r}.parquet",
                         columns=["word", "train_reduced", "dev_reduced", "in_W", "is_partner"])
    words = df["word"].tolist()
    train = df["train_reduced"].to_numpy(dtype=np.float64)
    dev = df["dev_reduced"].to_numpy(dtype=np.float64)
    eval_idx = np.flatnonzero(df["in_W"].to_numpy() | df["is_partner"].to_numpy())
    return words, train, dev, eval_idx


def run_unit(u: dict, outdir: str, frozen_sha: str) -> dict:
    t_unit = time.time()
    outdir = Path(outdir)
    path = unit_path(outdir, u)
    words, train, dev, eval_idx = load_sets(u["corpus"], u["r"])
    if u["weighting"] == "token":
        x, d = train, dev
    else:
        x, d = (train > 0).astype(np.float64), (dev > 0).astype(np.float64)

    is_char = u["V"] == "char"
    names = ["char"] if is_char else ["bpe", "unigram"]
    nmax = NMAX["char" if is_char else "sub"]
    n_eval_words = len(eval_idx)
    arrays: dict[str, np.ndarray] = {"eval_idx": eval_idx.astype(np.int64)}
    meta = unit_settings(u, frozen_sha)
    meta.update(n_pieces={}, tune={}, seconds={}, hard_vocab_limit={}, errors=[])

    for t in names:
        sec = meta["seconds"].setdefault(t, {})
        t0 = time.time()
        if is_char:
            pieces = tk.SYMBOLS
            seqs = tk.segment_chars(words)
        else:
            train_rows = np.flatnonzero(x > 0)
            prefix = SPM_DIR / f"{outdir.name}_{path.stem}_{t}"
            sp, pieces, info = tk.train_sp([words[i] for i in train_rows], x[train_rows], t, u["V"], prefix)
            sec["tokenizer"] = time.time() - t0
            meta["hard_vocab_limit"][t] = {k: info[k] for k in ("hard_vocab_limit_false", "vocab_size_error") if k in info}
            meta["errors"] += info["errors"]
            t0 = time.time()
            seqs = tk.segment(sp, pieces, words)
        V = len(pieces)
        meta["n_pieces"][t] = V
        tok, wid, pos = ngram.flatten(seqs)
        sec["segmentation"] = time.time() - t0

        arrays[f"pieces_{t}"] = np.array(pieces, dtype=str)
        count = np.bincount(tok, weights=x[wid], minlength=V)
        arrays[f"piece_train_count_{t}"] = np.rint(count).astype(np.int64)
        arrays[f"seg_ids_{t}"] = np.fromiter((j for i in eval_idx for j in seqs[i]), dtype=np.int32)
        arrays[f"seg_len_{t}"] = np.array([len(seqs[i]) for i in eval_idx], dtype=np.int32)
        del seqs

        t0 = time.time()
        T = ngram.Tables(tok, wid, pos, x, len(words), V, nmax)
        sec["tables"] = time.time() - t0

        lp_kn = np.full((nmax, n_eval_words), np.nan)
        lp_wb = np.full((nmax, n_eval_words), np.nan)
        S = np.zeros(nmax, dtype=np.int64)
        D_all = np.full((nmax, nmax, 3), np.nan)
        sec["tuning"] = sec["scoring"] = 0.0
        for n in range(1, nmax + 1):
            t0 = time.time()
            kn = ngram.Model(T, n, "kn")
            D, info = kn.tune(d, maxfun=MAXFUN)
            sec["tuning"] += time.time() - t0
            meta["tune"][f"{t}_{n}"] = info
            t0 = time.time()
            D_all[n - 1, :n] = D
            lp_kn[n - 1] = kn.logprob_words(D)[eval_idx]
            del kn
            lp_wb[n - 1] = ngram.Model(T, n, "wb").logprob_words(None)[eval_idx]
            S[n - 1] = T.S(n)
            sec["scoring"] += time.time() - t0
        assert np.isfinite(lp_kn).all() and np.isfinite(lp_wb).all(), f"non-finite log probability ({t})"
        arrays[f"lp_{t}_kn"] = lp_kn
        arrays[f"lp_{t}_wb"] = lp_wb
        arrays[f"S_{t}"] = S
        arrays[f"D_{t}"] = D_all

    meta["seconds_unit"] = time.time() - t_unit
    arrays["meta"] = np.array(json.dumps(meta, default=_jsonable))
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)
    return {"seconds": time.time() - t_unit, "n_pieces": meta["n_pieces"], "stages": meta["seconds"],
            "errors": meta["errors"], "hard_vocab_limit": meta["hard_vocab_limit"]}


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def build_units(args) -> list[dict]:
    """Execution order: char (token), token V first block, token V second block, then type weighting."""
    units: list[dict] = []
    for weighting in ("token", "type"):
        if weighting not in args.weightings:
            continue
        levels: list = []
        if not args.no_char:
            levels.append("char")
        if not args.only_char:
            order = VS_FIRST + VS_SECOND
            vs = order if args.vs is None else [v for v in order if v in args.vs] + [v for v in args.vs if v not in order]
            levels += vs
        for V in levels:
            units += [{"corpus": c, "r": r, "V": V, "weighting": weighting} for c in args.corpora for r in args.reps]
    return units


def run_pool(units: list[dict], outdir: Path, frozen_sha: str, workers: int) -> list[str]:
    """Run the units in order; a unit that raises (or kills its worker twice) is logged and skipped."""
    queue = deque(units)
    crashes: dict[str, int] = {}
    failed: list[str] = []
    t_start = time.time()
    done = 0
    while queue:
        running: dict = {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            broken = False
            while (queue and not broken) or running:
                while queue and not broken and len(running) < workers:
                    u = queue.popleft()
                    try:
                        running[ex.submit(run_unit, u, str(outdir), frozen_sha)] = u
                    except BrokenProcessPool:
                        queue.appendleft(u)
                        broken = True
                if not running:
                    break
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for fut in finished:
                    u = running.pop(fut)
                    name = unit_path(outdir, u).stem
                    try:
                        res = fut.result()
                    except BrokenProcessPool:
                        broken = True
                        crashes[name] = crashes.get(name, 0) + 1
                        if crashes[name] < 2:
                            logger.warning(f"worker pool broke while running {name}; will retry it")
                            queue.appendleft(u)
                        else:
                            logger.error(f"FAILED {name}: worker process died twice")
                            failed.append(name)
                        continue
                    except Exception:
                        logger.error(f"FAILED {name}\n{traceback.format_exc()}")
                        failed.append(name)
                        continue
                    done += 1
                    for msg in res["errors"]:
                        logger.error(f"!!! {name}: {msg}")
                    if any(v.get("hard_vocab_limit_false") for v in res["hard_vocab_limit"].values()):
                        logger.warning(f"{name}: hard_vocab_limit=False was needed: {res['hard_vocab_limit']}")
                    stages = "; ".join(f"{t}: " + " ".join(f"{k}={v:.1f}" for k, v in s.items())
                                       for t, s in res["stages"].items())
                    logger.info(f"done {name} in {res['seconds']:.1f}s (elapsed {time.time() - t_start:.0f}s, "
                                f"left {len(queue) + len(running)}) n_pieces={res['n_pieces']} | {stages}")
    logger.info(f"finished {done} units, {len(failed)} failed, {time.time() - t_start:.0f}s")
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="scratch/units")
    ap.add_argument("--corpora", nargs="+", default=CORPORA, choices=CORPORA)
    ap.add_argument("--reps", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--vs", nargs="+", type=int, default=None)
    ap.add_argument("--weightings", nargs="+", default=["token", "type"], choices=["token", "type"])
    ap.add_argument("--workers", type=int, default=2)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--only-char", action="store_true")
    group.add_argument("--no-char", action="store_true")
    args = ap.parse_args()

    (ROOT / "logs").mkdir(exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")
    logger.add(ROOT / "logs" / "run_grid.log", level="INFO",
               format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")

    if not FROZEN.exists():
        sys.exit(f"refusing to run: {FROZEN.name} does not exist")
    frozen_sha = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = ROOT / outdir
    outdir = outdir.resolve()
    if not outdir.is_relative_to(ROOT):
        sys.exit(f"--outdir must be inside {ROOT}")
    outdir.mkdir(parents=True, exist_ok=True)

    units = build_units(args)
    todo = [u for u in units if not is_done(unit_path(outdir, u), unit_settings(u, frozen_sha))]
    logger.info(f"{len(units)} units requested, {len(units) - len(todo)} already done, {len(todo)} to run "
                f"on {args.workers} workers -> {outdir.relative_to(ROOT)} (frozen sha256 {frozen_sha[:12]})")
    failed = run_pool(todo, outdir, frozen_sha, args.workers) if todo else []
    if failed:
        logger.error(f"failed units: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
