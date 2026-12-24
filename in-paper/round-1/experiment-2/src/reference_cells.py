"""Reference cells shared with other experiments, and the positive control for the deletion.

WikiText replicate 0 only.
* results/reference_cells.json: tokenizers (V=1000) and Witten-Bell models of orders 1..3 trained on the
  full training split (nothing withheld); token-level cross-entropy -sum f_test(w) log2 P(w) over the
  test-document words, and the number of stored n-grams S(n). No withheld-set quantity enters.
* results/positive_control.json: conditional cross-entropy on the DEVELOPMENT-half withheld types of
  KN models of orders 2 and 3 trained with and without withholding. The test half is never scored.

    .venv/bin/python reference_cells.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece as spm
from loguru import logger

import ngram
import scoring
import tokenizers as tk

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CORPUS, REP, V = "wikitext", 0, 1000


def build(words: list[str], x: np.ndarray, t: str, tag: str, nmax: int):
    """Tokenizer trained on the words with x > 0, all words segmented, count tables weighted by x."""
    rows = np.flatnonzero(x > 0)
    sp, pieces, info = tk.train_sp([words[i] for i in rows], x[rows], t, V,
                                   ROOT / "scratch" / "spm" / f"reference_{tag}_{t}")
    for msg in info["errors"]:
        logger.error(f"!!! {tag} {t}: {msg}")
    tok, wid, pos = ngram.flatten(tk.segment(sp, pieces, words))
    return ngram.Tables(tok, wid, pos, x, len(words), len(pieces), nmax), info


def main() -> None:
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")
    logger.add(ROOT / "logs" / "reference_cells.log", level="INFO", mode="w")
    RESULTS.mkdir(exist_ok=True)

    counts = pd.read_parquet(DATA / f"doc_counts_{CORPUS}_r{REP}.parquet", columns=["split", "word", "count"])
    table = counts.groupby(["word", "split"])["count"].sum().unstack(fill_value=0).sort_index()
    words = table.index.tolist()
    train, dev, test = (table[s].to_numpy(dtype=np.float64) for s in ("train", "dev", "test"))

    sets = pd.read_parquet(DATA / f"sets_{CORPUS}_r{REP}.parquet").set_index("word")
    assert sets.index.isin(table.index).all()
    aligned = sets.reindex(words)
    in_sets = aligned["y"].notna().to_numpy()
    in_W = aligned["in_W"].fillna(False).to_numpy(dtype=bool)
    train_red = np.where(in_W, 0.0, train)
    dev_red = np.where(in_W, 0.0, dev)
    assert np.array_equal(train_red[in_sets], aligned["train_reduced"].to_numpy()[in_sets])
    assert np.array_equal(dev_red[in_sets], aligned["dev_reduced"].to_numpy()[in_sets])
    held = in_W & (aligned["half"].to_numpy() == 0)  # development half only
    y = aligned["y"].to_numpy()[held].astype(np.float64)
    f_test = test / test.sum()

    reference = {"corpus": CORPUS, "replicate": REP, "V": V, "weighting": "token", "smoother": "wb",
                 "training": "full training split, nothing withheld", "sentencepiece": spm.__version__,
                 "n_test_tokens": int(test.sum()), "tokenizers": {}}
    control = {"corpus": CORPUS, "replicate": REP, "V": V, "set": "development-half withheld types",
               "n_types": int(held.sum()), "uniform_bits": float(np.log2(held.sum())), "cells": {}}

    for t in ("bpe", "unigram"):
        T_full, info = build(words, train, t, "full", 3)
        cell = {"n_pieces": info["n_pieces"], "hard_vocab_limit_false": info["hard_vocab_limit_false"], "orders": {}}
        for n in (1, 2, 3):
            lp = ngram.Model(T_full, n, "wb").logprob_words(None)
            ce = float(-np.sum(f_test[test > 0] * lp[test > 0]))
            cell["orders"][str(n)] = {"ce_bits": ce, "S": int(T_full.S(n))}
            logger.info(f"reference {t} order {n}: CE={ce:.6f} bits, S={T_full.S(n)}")
        reference["tokenizers"][t] = cell

        T_red, _ = build(words, train_red, t, "reduced", 3)
        for n in (2, 3):
            out = {}
            for label, T, d in (("without_withholding", T_full, dev), ("with_withholding", T_red, dev_red)):
                model = ngram.Model(T, n, "kn")
                D, tune_info = model.tune(d, maxfun=150)
                lp = model.logprob_words(D)[held]
                a = scoring.fit_exponent(lp, y)
                out[label] = {"ce_bits": float(scoring.ce(lp, y, a)), "exponent": float(a),
                              "converged": bool(tune_info["converged"])}
            drop = out["with_withholding"]["ce_bits"] - out["without_withholding"]["ce_bits"]
            out["drop_bits"] = drop
            control["cells"][f"{t}_order{n}"] = out
            logger.info(f"positive control {t} order {n}: with={out['with_withholding']['ce_bits']:.4f} "
                        f"without={out['without_withholding']['ce_bits']:.4f} drop={drop:.4f} bits")

    (RESULTS / "reference_cells.json").write_text(json.dumps(reference, indent=2))
    (RESULTS / "positive_control.json").write_text(json.dumps(control, indent=2))
    logger.info("wrote results/reference_cells.json and results/positive_control.json")


if __name__ == "__main__":
    main()
