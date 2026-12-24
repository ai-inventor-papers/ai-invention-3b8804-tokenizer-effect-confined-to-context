#!/usr/bin/env python3
"""make_sets.py -- build per-replicate withholding sets and matched in-training partners.

Usage (from the directory holding this file):
    .venv/bin/python make_sets.py

Reads  data/doc_counts_{corpus}_r{r}.parquet   (written by prep_data.py)
Writes data/sets_{corpus}_r{r}.parquet         (zstd; one row per word of U, sorted by word)
       data/sets_summary.json                  (per corpus/replicate summary numbers)

Definitions (per corpus and replicate r):
  y(w)              count of w over ALL train+dev+test documents of replicate r
  y_devtest(w)      count of w over dev+test documents only
  train_full(w)     count of w in train documents
  dev_full(w)       count of w in dev documents
  n_docs(w)         number of documents (all splits) containing w
  types             all words with y >= 1
  top500            first 500 of types sorted by (-y, w); never withheld
  md(s)             int(hashlib.md5(s.encode()).hexdigest(), 16)
  W                 {w in types, w not in top500, md(w) % 5 == r}   (withheld)
  half(w)           md('split:' + w) % 2   (0 = development half, 1 = test half)
  train_reduced(w)  train_full(w) if w not in W else 0
  dev_reduced(w)    dev_full(w)   if w not in W else 0
  pool              types not in top500, not in W, with train_reduced >= 1
  buckets           pool bucketed by (floor(log2 y(w)), len(w)), each bucket sorted alphabetically
  matching          rng = random.Random(10000 + r); for w in sorted(W, key=lambda w: md('match:' + w)):
                      take bucket (floor(log2 y(w)), len(w)); if empty, take the sorted concatenation
                      of buckets (b, len-1) and (b, len+1); if still empty w stays unmatched;
                      draw one with rng.randrange and REMOVE it from its bucket (no replacement).
                      The partner inherits w's half.
  U                 union of {w: train_reduced>0}, {w: dev_reduced>0}, all of W and all partners.

sets parquet columns: word, y, y_devtest, train_reduced, dev_reduced, n_docs, in_W, half,
                      is_partner, partner   (half = -1 for words that are neither W nor partner).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

# --------------------------------------------------------------------------- paths
W_DIR = Path(__file__).resolve().parent
DATA = W_DIR / "data"
LOGS = W_DIR / "logs"
DATA.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")
logger.add(LOGS / "make_sets.log", level="DEBUG",
           format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}", mode="w")

# --------------------------------------------------------------------------- constants
CORPORA = ("wikitext", "gutenberg")
N_REPLICATES = 5
TOP_K = 500
SPLITS = ("train", "dev", "test")

SETS_SCHEMA = pa.schema([
    pa.field("word", pa.string()),
    pa.field("y", pa.int32()),
    pa.field("y_devtest", pa.int32()),
    pa.field("train_reduced", pa.int32()),
    pa.field("dev_reduced", pa.int32()),
    pa.field("n_docs", pa.int32()),
    pa.field("in_W", pa.bool_()),
    pa.field("half", pa.int8()),
    pa.field("is_partner", pa.bool_()),
    pa.field("partner", pa.string()),
])


def md(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def floor_log2(x: int) -> int:
    assert x >= 1
    return x.bit_length() - 1


# --------------------------------------------------------------------------- load & aggregate
def load_rep(corpus: str, r: int):
    """Aggregate doc_counts parquet of (corpus, r) into per-word arrays (sorted by word)."""
    path = DATA / f"doc_counts_{corpus}_r{r}.parquet"
    tbl = pq.read_table(path, columns=["split", "word", "doc_id", "count"])
    # cast dictionary columns (if any) to plain strings so that sorting is lexicographic
    tbl = tbl.cast(pa.schema([("split", pa.string()), ("word", pa.string()),
                              ("doc_id", pa.int32()), ("count", pa.int64())]))
    df = tbl.to_pandas()
    df["count"] = df["count"].astype(np.int64)

    g = df.groupby(["word", "split"], sort=True, observed=True)["count"].sum().unstack(fill_value=0)
    g = g.reindex(columns=list(SPLITS), fill_value=0)
    words = g.index.tolist()                      # sorted alphabetically (lexicographic)
    train_full = g["train"].to_numpy(dtype=np.int64)
    dev_full = g["dev"].to_numpy(dtype=np.int64)
    test_full = g["test"].to_numpy(dtype=np.int64)

    nd = df.groupby("word", sort=True, observed=True)["count"].size()
    nd = nd.reindex(g.index).to_numpy(dtype=np.int64)
    n_docs_split = df.groupby("split", observed=True)["doc_id"].nunique().to_dict()

    return {
        "words": words, "train_full": train_full, "dev_full": dev_full, "test_full": test_full,
        "n_docs": nd, "n_docs_split": {str(k): int(v) for k, v in n_docs_split.items()},
        "n_rows": len(df),
    }


def hash_from_arrays(words, counts) -> str:
    payload = "".join(f"{w}\t{int(c)}\n" for w, c in zip(words, counts) if int(c) > 0)
    return hashlib.sha256(payload.encode()).hexdigest()


# --------------------------------------------------------------------------- one replicate
def build_one(corpus: str, r: int, data_summary: dict, hashes: dict):
    t0 = time.time()
    d = load_rep(corpus, r)
    words = d["words"]
    train_full = d["train_full"]
    dev_full = d["dev_full"]
    test_full = d["test_full"]
    nd = d["n_docs"]
    n = len(words)

    y = train_full + dev_full + test_full
    y_devtest = dev_full + test_full
    assert int(y.min()) >= 1, f"{corpus} r{r}: a word has y == 0"
    assert int(y.sum()) == int(train_full.sum() + dev_full.sum() + test_full.sum())

    # cross-check with prep_data summary and full_train hash
    s_rep = data_summary[corpus]["replicates"][str(r)]
    for split, arr in (("train", train_full), ("dev", dev_full), ("test", test_full)):
        assert int(arr.sum()) == int(s_rep[split]["n_words"]), (corpus, r, split, "n_words mismatch")
        # docs with zero cleaned words (wikitext) are listed in doc_ids but have no (doc, word) rows
        assert d["n_docs_split"][split] == int(s_rep[split]["n_docs_nonempty"]), \
            (corpus, r, split, "n_docs_nonempty mismatch", d["n_docs_split"][split],
             s_rep[split]["n_docs_nonempty"])
        assert int(s_rep[split]["n_docs_nonempty"]) <= int(s_rep[split]["n_docs"])
    assert len(words) == len(set(words)), "duplicate word in groupby index"
    h = hash_from_arrays(words, train_full)
    assert h == hashes[corpus][str(r)], f"{corpus} r{r}: full_train hash mismatch vs hashes.json"
    logger.info(f"{corpus} r{r}: {n:,} types, {d['n_rows']:,} (doc,word) rows, full_train hash OK")

    # ---- top500 (never withheld): first 500 of types sorted by (-y, w)
    order = sorted(range(n), key=lambda i: (-int(y[i]), words[i]))
    assert n >= TOP_K
    top_idx = order[:TOP_K]
    top_set = {words[i] for i in top_idx}

    # ---- withheld set W and halves
    W_set = set()
    for i in range(n):
        w = words[i]
        if w in top_set:
            continue
        if md(w) % N_REPLICATES == r:
            W_set.add(w)
    W_list = sorted(W_set)
    half_map = {w: md("split:" + w) % 2 for w in W_list}
    logger.info(f"{corpus} r{r}: |top500|={len(top_set)} |W|={len(W_set)} "
                f"(eligible={n - len(top_set)})")

    # ---- reduced counts
    idx = {w: i for i, w in enumerate(words)}
    is_W = np.zeros(n, dtype=bool)
    is_W[[idx[w] for w in W_list]] = True
    train_reduced = np.where(is_W, 0, train_full)
    dev_reduced = np.where(is_W, 0, dev_full)
    r_idx = np.flatnonzero(is_W)
    assert np.all(train_reduced[r_idx] == 0) and np.all(dev_reduced[r_idx] == 0)

    # ---- buckets of matched in-training types
    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for i, w in enumerate(words):
        if w in top_set or is_W[i]:
            continue
        if int(train_reduced[i]) >= 1:
            buckets[(floor_log2(int(y[i])), len(w))].append(w)
    for k in buckets:
        buckets[k].sort()
    pool_size = sum(len(v) for v in buckets.values())
    logger.info(f"{corpus} r{r}: pool={pool_size:,} types in {len(buckets):,} buckets")

    # ---- matching (no replacement)
    rng = random.Random(10000 + r)
    partner_of: dict[str, str] = {}
    matched_to: dict[str, str] = {}
    n_from_same, n_from_adj = 0, 0
    draw_order = sorted(W_list, key=lambda w: md("match:" + w))
    for w in draw_order:
        i = idx[w]
        b = floor_log2(int(y[i]))
        L = len(w)
        bucket = buckets.get((b, L))
        if bucket:
            j = rng.randrange(len(bucket))
            p = bucket.pop(j)
            n_from_same += 1
        else:
            cands = sorted(buckets.get((b, L - 1), []) + buckets.get((b, L + 1), []))
            if not cands:
                continue                       # unmatched
            j = rng.randrange(len(cands))
            p = cands[j]
            buckets[(b, len(p))].remove(p)
            n_from_adj += 1
        partner_of[w] = p
        matched_to[p] = w
        half_map[p] = half_map[w]

    # ---- assertions on the matching
    for w, p in partner_of.items():
        assert p not in W_set, f"partner {p} in W"
        assert p not in top_set, f"partner {p} in top500"
        ip, iw = idx[p], idx[w]
        assert int(train_reduced[ip]) >= 1, f"partner {p} has train_reduced 0"
        assert floor_log2(int(y[ip])) == floor_log2(int(y[iw])), f"partner {p} wrong y bucket"
        assert abs(len(p) - len(w)) <= 1, f"partner {p} length differs by >1"
    assert len(set(partner_of.values())) == len(partner_of), "partners are not unique"
    assert len(matched_to) == len(partner_of)
    assert all(matched_to[p] == w for w, p in partner_of.items())
    logger.info(f"{corpus} r{r}: matched={len(partner_of)} (same-length bucket={n_from_same}, "
                f"adjacent-length={n_from_adj}), unmatched={len(W_set) - len(partner_of)}")

    # ---- universe U (words already sorted lexicographically)
    in_U = (train_reduced > 0) | (dev_reduced > 0) | is_W
    for p in matched_to:
        in_U[idx[p]] = True
    u_idx = np.flatnonzero(in_U)
    assert len(u_idx) == len(set(words[i] for i in u_idx))
    # every W word and every partner is in U; every pool word (train_reduced>=1) is in U
    assert is_W[u_idx].any()

    # ---- per-word output columns
    n_U = len(u_idx)
    y_out = y[u_idx].astype(np.int32)
    yd_out = y_devtest[u_idx].astype(np.int32)
    tr_out = train_reduced[u_idx].astype(np.int32)
    dv_out = dev_reduced[u_idx].astype(np.int32)
    nd_out = nd[u_idx].astype(np.int32)
    inW_out = is_W[u_idx]
    half_out = np.full(n_U, -1, dtype=np.int8)
    isp_out = np.zeros(n_U, dtype=bool)
    partner_out = [""] * n_U
    for j, i in enumerate(u_idx):
        w = words[i]
        if is_W[i]:
            half_out[j] = half_map[w]
            partner_out[j] = partner_of.get(w, "")
        elif w in matched_to:
            half_out[j] = half_map[w]
            isp_out[j] = True
            partner_out[j] = matched_to[w]
    # no word is both in W and a partner
    assert not np.any(inW_out & isp_out)
    # sanity: every W word in U, every partner in U
    w_in_u = set(words[i] for i in u_idx)
    assert W_set <= w_in_u and set(matched_to) <= w_in_u

    tbl = pa.Table.from_arrays([
        pa.array([words[i] for i in u_idx], type=pa.string()),
        pa.array(y_out, type=pa.int32()),
        pa.array(yd_out, type=pa.int32()),
        pa.array(tr_out, type=pa.int32()),
        pa.array(dv_out, type=pa.int32()),
        pa.array(nd_out, type=pa.int32()),
        pa.array(inW_out, type=pa.bool_()),
        pa.array(half_out, type=pa.int8()),
        pa.array(isp_out, type=pa.bool_()),
        pa.array(partner_out, type=pa.string()),
    ], schema=SETS_SCHEMA)
    out_path = DATA / f"sets_{corpus}_r{r}.parquet"
    pq.write_table(tbl, str(out_path), compression="zstd")
    logger.info(f"{corpus} r{r}: wrote {out_path.name} ({n_U:,} rows, {out_path.stat().st_size/1e6:.2f} MB)")

    # ---- summary numbers
    n_top = len(top_set)
    eligible = n - n_top
    n_W = len(W_set)
    half0 = sum(1 for w in W_list if half_map[w] == 0)
    half1 = n_W - half0
    n_matched = len(partner_of)
    n_exact = sum(1 for w, p in partner_of.items() if len(p) == len(w))
    n_adj_len = sum(1 for w, p in partner_of.items() if len(p) == len(w) + 1 or len(p) == len(w) - 1)
    n_types_red_train = int(np.sum(train_reduced >= 1))
    # test-support counts (diagnostic; y(w) >= 1 holds for every type by construction)
    H = int(sum(1 for w in W_list if half_map[w] == 1))
    H_test_occurs = int(sum(1 for w in W_list if half_map[w] == 1 and int(test_full[idx[w]]) >= 1))
    H_devtest_occurs = int(sum(1 for w in W_list if half_map[w] == 1 and int(y_devtest[idx[w]]) >= 1))
    H_half0_test_occurs = int(sum(1 for w in W_list if half_map[w] == 0 and int(test_full[idx[w]]) >= 1))

    summary = {
        "n_types": n,
        "n_top500": n_top,
        "n_W": n_W,
        "eligible_types": eligible,
        "share_eligible_withheld": n_W / eligible,
        "share_W_half0": half0 / n_W,
        "share_W_half1": half1 / n_W,
        "n_W_half0": half0,
        "n_W_half1": half1,
        "H": H,                                  # |W| with y>=1 in test half (all W have y>=1)
        "H_test_occurs_in_test_split": H_test_occurs,
        "H_devtest_occurs_in_devtest_splits": H_devtest_occurs,
        "n_W_half0_occurs_in_test_split": H_half0_test_occurs,
        "n_matched": n_matched,
        "n_unmatched": n_W - n_matched,
        "match_share": n_matched / n_W,
        "n_exact_length_matched": n_exact,
        "exact_length_match_share": n_exact / n_W,
        "exact_length_share_of_matched": n_exact / n_matched if n_matched else 0.0,
        "n_adjacent_length_matched": n_adj_len,
        "n_U": n_U,
        "n_types_reduced_train": n_types_red_train,
        "n_pool_bucket_types": pool_size,
        "full_train_hash": h,
        "n_docs_in_rep": {s: d["n_docs_split"][s] for s in SPLITS},
    }
    logger.info(f"{corpus} r{r} done in {time.time()-t0:.1f}s: |W|={n_W} H={H} matched={n_matched} "
                f"({summary['match_share']:.3f}) exact={n_exact}/{n_matched} |U|={n_U} "
                f"reduced_train_types={n_types_red_train:,}")
    return summary


def main() -> None:
    t_all = time.time()
    logger.info(f"make_sets.py start; workspace={W_DIR}")
    with open(DATA / "data_summary.json", encoding="utf-8") as f:
        data_summary = json.load(f)
    with open(DATA / "hashes.json", encoding="utf-8") as f:
        hashes = json.load(f)

    sets_summary = {
        "_definitions": {
            "types": "words with y>=1 (all train+dev+test documents of the replicate)",
            "top500": "first 500 of types sorted by (-y, word); never withheld",
            "W": "types not in top500 with md(word) % 5 == replicate",
            "half": "md('split:'+word) % 2; 0 = development half, 1 = test half; partners inherit it",
            "H": "|W| with y>=1 in the test half; every W word has y>=1 by construction, so H = |W in half 1|",
            "H_test_occurs_in_test_split": "W words in half 1 that occur >=1 time in the test split documents",
            "match_share": "number of matched W words / |W|",
            "exact_length_match_share": "matched pairs with len(partner)==len(word) / |W|",
            "exact_length_share_of_matched": "matched pairs with len(partner)==len(word) / number matched",
            "n_types_reduced_train": "types with train_reduced >= 1 (size of the reduced training vocab)",
        },
    }
    for corpus in CORPORA:
        sets_summary[corpus] = {}
        for r in range(N_REPLICATES):
            s = build_one(corpus, r, data_summary, hashes)
            sets_summary[corpus][str(r)] = s

    with open(DATA / "sets_summary.json", "w", encoding="utf-8") as f:
        json.dump(sets_summary, f, indent=2)
    logger.info("wrote sets_summary.json")
    logger.info(f"ALL DONE in {time.time()-t_all:.1f}s")

    # compact overview on stdout
    for corpus in CORPORA:
        for r in range(N_REPLICATES):
            s = sets_summary[corpus][str(r)]
            logger.info(f"SUMMARY {corpus} r{r}: n_types={s['n_types']} n_W={s['n_W']} "
                f"share_elig={s['share_eligible_withheld']:.4f} half0={s['share_W_half0']:.3f} "
                f"half1={s['share_W_half1']:.3f} H={s['H']} match={s['match_share']:.3f} "
                f"exact={s['exact_length_match_share']:.3f} |U|={s['n_U']} red_train={s['n_types_reduced_train']}")


if __name__ == "__main__":
    main()
