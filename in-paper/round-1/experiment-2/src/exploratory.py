"""Two post hoc, exploratory tables, added after the primary results were seen (outside the Holm family).

1. results/exploratory_order3_100k.csv: G and I at order 3 and 100,000 stored n-grams. The frozen setting
   (order 3, 200,000) is out of reach for the Gutenberg replicates, so this is the order-3 size both corpora reach.
2. results/exploratory_equal_vocabulary.csv: G on withheld test-half types when both tokenizers have the SAME
   vocabulary size V (the common practice), next to the difference in stored n-grams at that V.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
from loguru import logger

import core
from analyse import summarise

CORPORA = ["wikitext", "gutenberg"]
REPS = list(range(5))


def order3_100k() -> pd.DataFrame:
    rows = []
    for corpus in CORPORA:
        values: dict[str, list[float]] = {"G_H_order3_100k": [], "I_order3_100k": [], "G_Hm_order3_100k": [],
                                          "G_Im_order3_100k": []}
        for r in REPS:
            sets = core.Sets.get(corpus, r, "y")
            m = {t: core.matched_size(corpus, r, "token", "kn", t, 3, 100_000) for t in ("bpe", "unigram")}
            g = {s: np.nan for s in core.TEST_SETS}
            if all(m.values()):
                g = {s: core.gap(m["bpe"]["q"][s], m["unigram"]["q"][s], sets.y[s]) for s in core.TEST_SETS}
            values["G_H_order3_100k"].append(g["H"])
            values["G_Hm_order3_100k"].append(g["Hm"])
            values["G_Im_order3_100k"].append(g["Im"])
            values["I_order3_100k"].append(g["Hm"] - g["Im"])
        rows += [{"status": "post hoc exploratory", "corpus": corpus, "contrast": k, **summarise(v, REPS)}
                 for k, v in values.items()]
    return pd.DataFrame(rows)


def equal_vocabulary() -> pd.DataFrame:
    grid = pd.read_parquet("results/grid.parquet")
    grid = grid[(grid.weighting == "token") & (grid.smoother == "kn") & (grid.tokenizer != "char")]
    wide = grid.pivot_table(index=["corpus", "order", "V", "replicate"], columns="tokenizer", values=["ce_H", "S"])
    rows = []
    for (corpus, order, v), g in wide.groupby(level=["corpus", "order", "V"]):
        gap = (g[("ce_H", "bpe")] - g[("ce_H", "unigram")]).droplevel(["corpus", "order", "V"]).sort_index()
        ratio = (g[("S", "unigram")] / g[("S", "bpe")]).mean()
        rows.append({"status": "post hoc exploratory", "corpus": corpus, "order": order, "V": v,
                     "stored_ngrams_bpe": g[("S", "bpe")].mean(), "stored_ngrams_unigram": g[("S", "unigram")].mean(),
                     "stored_ngrams_ratio_unigram_over_bpe": ratio,
                     **summarise(gap.tolist(), [int(i) for i in gap.index])})
    return pd.DataFrame(rows)


@logger.catch(reraise=True)
def main() -> None:
    a = order3_100k()
    a.to_csv("results/exploratory_order3_100k.csv", index=False)
    b = equal_vocabulary()
    b.to_csv("results/exploratory_equal_vocabulary.csv", index=False)
    fmt = lambda x: f"{x:.4f}"
    logger.info("\n" + a[["corpus", "contrast", "mean", "ci95_lo", "ci95_hi", "p_raw", "majority_sign_count"]]
                .to_string(index=False, float_format=fmt))
    logger.info("\n" + b[b.V.isin([220, 1000, 3300, 12000])][
        ["corpus", "order", "V", "mean", "ci95_lo", "ci95_hi", "stored_ngrams_ratio_unigram_over_bpe"]]
        .to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
