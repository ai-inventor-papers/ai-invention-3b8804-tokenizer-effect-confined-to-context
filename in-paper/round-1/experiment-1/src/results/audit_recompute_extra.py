#!/usr/bin/env python3
"""Second part of the independent re-derivation (claims audit_recompute.py does not cover).
Reads only results/units/*.npz and data/counts_*.parquet; imports no project code."""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parent.parent
UNITS = WS / "results" / "units"
CORPORA, REPS, TOKS = ("wikitext", "gutenberg"), range(5), ("bpe", "unigram")
MIDPOINTS = {269, 406, 612, 866, 1225}
PRIMARY = ((2, 20000), (2, 50000), (3, 200000))


def load(corpus, rep, tok, variant="main"):
    out = {}
    for f in glob.glob(str(UNITS / f"{corpus}_r{rep}_{tok}_V*_{variant}.npz")):
        V = int(re.search(r"_V(\d+)_", Path(f).name).group(1))
        with np.load(f, allow_pickle=False) as z:
            out[V] = {k: z[k] for k in ("ce_dev", "ce_test", "S", "orders", "seg")}
    return out


def at_size(units, n, B, skip=frozenset()):
    """Kneser-Ney test CE at B stored n-grams, linear in ln S between neighbouring V."""
    pts = []
    for V in sorted(v for v in units if v not in skip):
        u = units[V]
        j = list(u["orders"]).index(n)
        pts.append((u["S"][j], u["ce_dev"][0, j], u["ce_test"][0, j]))
    found = []
    for (s0, d0, t0), (s1, d1, t1) in zip(pts, pts[1:]):
        if min(s0, s1) <= B <= max(s0, s1) and s0 != s1:
            a = (np.log(B) - np.log(s0)) / (np.log(s1) - np.log(s0))
            found.append(((1 - a) * d0 + a * d1, (1 - a) * t0 + a * t1))
    return min(found)[1] if found else np.nan


res = {}
main = {(c, r, t): load(c, r, t) for c in CORPORA for r in REPS for t in TOKS}

# 1. share of test tokens in one piece; share of test types ending in a lone '$'
seg = []
for c in CORPORA:
    for V in (16000, 32000):
        for t in TOKS:
            one, lone = [], []
            for r in REPS:
                words = str(main[c, r, t][V]["seg"]).split("\n")
                n = pd.read_parquet(WS / "data" / f"counts_{c}_r{r}_test.parquet")["count"].to_numpy(float)
                one.append(n[np.array([" " not in s for s in words])].sum() / n.sum())
                lone.append(np.mean([s.split(" ")[-1] == "$" for s in words]))
            seg.append({"corpus": c, "V": V, "tok": t, "one_piece_mean": np.mean(one), "one_piece_min": min(one),
                        "one_piece_max": max(one), "lone_dollar_mean": np.mean(lone)})
res["segmentation"] = seg

# 2. development CE: Kneser-Ney above Witten-Bell (all units except the interpolation-check ones)
total, worse, worst, by_order = 0, 0, 0.0, {}
for f in glob.glob(str(UNITS / "*.npz")):
    if "_interp_" in f:
        continue
    with np.load(f, allow_pickle=False) as z:
        for n, d in zip(z["orders"], z["ce_dev"][0] - z["ce_dev"][1]):
            total += 1
            if d > 1e-12:
                worse, worst = worse + 1, max(worst, float(d))
                by_order[int(n)] = by_order.get(int(n), 0) + 1
res["kn_above_wb_on_dev"] = {"cells": total, "worse": worse, "share": worse / total, "max_bits": worst, "by_order": by_order}

# 3. gap at matched size with and without the added midpoint vocabulary sizes
sens = []
for c in CORPORA:
    for n, B in PRIMARY:
        g = {}
        for name, skip in (("with", frozenset()), ("without", frozenset(MIDPOINTS))):
            g[name] = np.mean([at_size(main[c, r, "bpe"], n, B, skip) - at_size(main[c, r, "unigram"], n, B, skip)
                               for r in REPS])
        sens.append({"corpus": c, "n": n, "B": B, "gap_with": g["with"], "gap_without": g["without"],
                     "moved": g["with"] - g["without"]})
res["midpoint_sensitivity"] = sens

# 4. interpolation error on the original grid against directly trained models (replicate 0)
errs = []
for c in CORPORA:
    for t in TOKS:
        for n, B in PRIMARY:
            direct = load(c, 0, t, f"interp_n{n}")
            if not direct:
                continue
            u = min(direct.values(), key=lambda x: abs(x["S"][list(x["orders"]).index(n)] - B))
            j = list(u["orders"]).index(n)
            S = u["S"][j]
            approx = at_size(main[c, 0, t], n, S, frozenset(MIDPOINTS))
            errs.append({"corpus": c, "tok": t, "n": n, "B": B, "direct_S": int(S), "error_bits": float(approx - u["ce_test"][0, j])})
res["interpolation_error"] = errs

# 5. WikiText gaps at the compressed-size budget that corresponds to 200,000 stored n-grams
units = {}
for r in REPS:
    for t in TOKS:
        for f in glob.glob(str(UNITS / f"wikitext_r{r}_{t}_V*_main.npz")):
            V = int(re.search(r"_V(\d+)_", Path(f).name).group(1))
            with np.load(f, allow_pickle=False) as z:
                units.setdefault((r, t), {})[V] = {k: z[k] for k in ("ce_dev", "ce_test", "S", "orders", "comp_bytes")}


def series(u, n, key):
    out = []
    for V in sorted(u):
        j = list(u[V]["orders"]).index(n)
        out.append((u[V]["S"][j], u[V]["comp_bytes"][j], u[V]["ce_dev"][0, j], u[V]["ce_test"][0, j]))
    return out


def interpolate(pts, x, xi, yi):
    found = []
    for a, b in zip(pts, pts[1:]):
        lo, hi = a[xi], b[xi]
        if np.isfinite(lo) and np.isfinite(hi) and lo != hi and min(lo, hi) <= x <= max(lo, hi):
            w = (np.log(x) - np.log(lo)) / (np.log(hi) - np.log(lo))
            found.append(((1 - w) * a[2] + w * b[2], (1 - w) * a[yi] + w * b[yi]))
    return min(found)[1] if found else np.nan


budget = np.exp(np.mean([np.log(interpolate(series(units[r, t], 3, "S"), 200000, 0, 1)) for r in REPS for t in TOKS]))
gaps = {"order3": [], "best": []}
for r in REPS:
    fixed, best = {}, {}
    for t in TOKS:
        fixed[t] = interpolate(series(units[r, t], 3, "S"), budget, 1, 3)
        cand = [(u["ce_dev"][0, j], u["ce_test"][0, j]) for u in units[r, t].values()
                for j in range(len(u["orders"])) if u["comp_bytes"][j] <= budget]
        best[t] = min(cand)[1]
    gaps["order3"].append(fixed["bpe"] - fixed["unigram"])
    gaps["best"].append(best["bpe"] - best["unigram"])
res["compressed_200k_wikitext"] = [
    {"contrast": k, "budget_bytes": int(budget), "mean": np.mean(g), "ci_low": np.mean(g) - 2.776 * np.std(g, ddof=1) / 5 ** 0.5,
     "ci_high": np.mean(g) + 2.776 * np.std(g, ddof=1) / 5 ** 0.5} for k, g in gaps.items()]

# 6. Pearson r on seen words (test count >= 5) for the best models within 50,000 stored n-grams
corr = []
for c in CORPORA:
    diffs = []
    for r in REPS:
        pw = pd.read_parquet(WS / "results" / "per_word" / f"{c}_r{r}.parquet")
        keep = (pw.train_count > 0) & (pw.test_count >= 5)
        got = {}
        for t in TOKS:
            cand = [(u["ce_dev"][0, j], V, int(n)) for V, u in main[c, r, t].items()
                    for j, n in enumerate(u["orders"]) if u["S"][j] <= 50000]
            _, V, n = min(cand)
            got[t] = np.corrcoef(pw.loc[keep, f"log2p_{t}_n{n}_V{V}"], np.log(pw.loc[keep, "test_count"]))[0, 1]
        diffs.append(got["bpe"] - got["unigram"])
    corr.append({"corpus": c, "pearson_bpe_minus_unigram": np.mean(diffs)})
res["correlation_best_50k"] = corr

# 7. paired document bootstrap, Gutenberg, order 2 at 20,000 (1,000 resamples)
parts = {}
for r in REPS:
    for t in TOKS:
        files = {int(re.search(r"_V(\d+)_", f).group(1)): f
                 for f in glob.glob(str(UNITS / f"gutenberg_r{r}_{t}_V*_main.npz"))}
        pts = []
        for V in sorted(files):
            with np.load(files[V], allow_pickle=False) as z:
                j = list(z["orders"]).index(2)
                pts.append((z["S"][j], z["ce_dev"][0, j], z["doc_loss"][0, j], z["doc_tokens"]))
        found = []
        for a, b in zip(pts, pts[1:]):
            if min(a[0], b[0]) <= 20000 <= max(a[0], b[0]) and a[0] != b[0]:
                w = (np.log(20000) - np.log(a[0])) / (np.log(b[0]) - np.log(a[0]))
                found.append(((1 - w) * a[1] + w * b[1], (1 - w) * a[2] + w * b[2], a[3]))
        parts[r, t] = min(found, key=lambda x: x[0])[1:]
rng = np.random.default_rng(0)
boot = np.zeros(1000)
for r in REPS:
    (lb, n), (lu, _) = parts[r, "bpe"], parts[r, "unigram"]
    idx = rng.integers(0, len(n), size=(1000, len(n)))
    boot += (lb - lu)[idx].sum(1) / n[idx].sum(1) / len(REPS)
res["bootstrap_gutenberg_order2_20k"] = {"low": float(np.percentile(boot, 2.5)), "high": float(np.percentile(boot, 97.5))}

(WS / "results" / "audit_recompute_extra.json").write_text(json.dumps(res, indent=1, default=float))
for k, v in res.items():
    print(f"== {k}")
    print(pd.DataFrame(v).to_string(index=False) if isinstance(v, list) else json.dumps(v))
