#!/usr/bin/env python3
"""Share of test tokens encoded as one piece, and of test types ending in a lone '$' piece
(main units, mean over replicates). Writes results/segmentation_stats.csv."""
import json

import numpy as np
import pandas as pd

import config

rows = []
for corpus in config.CORPORA:
    for V in (1000, 16000, 32000):
        for tok in ("bpe", "unigram"):
            vals = []
            for rep in config.REPS:
                f = config.paths("full").UNITS / f"{corpus}_r{rep}_{tok}_V{V}_main.npz"
                with np.load(f, allow_pickle=False) as z:
                    k = z["pieces_per_test_word"].astype(float)
                    segs = str(z["seg"]).split("\n")
                test = pd.read_parquet(config.counts_path("full", corpus, rep, "test"))
                n = test["count"].to_numpy(float)
                lone = np.array([s.split(" ")[-1] == "$" for s in segs])
                vals.append((n[k == 1].sum() / n.sum(), (n * k).sum() / n.sum(), lone.mean()))
            a, b, c = np.mean(vals, axis=0)
            rows.append({"corpus": corpus, "vocab_size": V, "tokenizer": tok, "n_replicates": len(vals),
                         "share_test_tokens_single_piece": a, "pieces_per_test_token": b,
                         "share_test_types_ending_in_lone_dollar": c})
pd.DataFrame(rows).to_csv(config.paths("full").RES / "segmentation_stats.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
