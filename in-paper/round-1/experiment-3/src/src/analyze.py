"""All analysis of the grid rows: matched-size tables, contrasts, inference, checks, figures, method_out.json."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import zlib
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
CHART_GEN = "/ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py"

CONDITIONS = ["bpe_native", "bpe_viterbi", "bpe_longest", "unigram_native", "unigram_viterbi", "unigram_longest"]
CORPORA = {"wikitext": "WikiText-103", "gutenberg": "Project Gutenberg"}
PRIMARY = [(2, 20000), (2, 50000), (3, 200000)]
# 150000 is EXPLORATORY: chosen after seeing that Gutenberg order-3 models never reach 200000 stored n-grams
EXPLORATORY_BUDGETS = [150000]
BUDGETS = [20000, 50000, 150000, 200000]
ROBUSTNESS_QUANTITIES = ["G", "vocab_viterbi", "seg_viterbi", "vocab_longest", "G_all"]
PCHIP_LIMIT = 0.02
MATCH_ORDERS = (2, 3)
SMOOTHINGS = ("kn", "wb")
RULES = ("viterbi", "longest")
MARGIN = 0.02
N_BOOT = 1000
BOOT_SEED = 20261223
INTERP = ["CE", "CE_dev", "neglog2C", "CE_canonical", "CE_all"]
VECTORS = ["doc_loss", "doc_loss_all"]
PRIMARY_QUANTITIES = ["vocab_viterbi", "seg_viterbi", "G_minus_Gall"]


# ---------------------------------------------------------------- quantities

def _terms(*items):
    return list(items)


def quantity_definitions() -> dict:
    """name -> list of (condition, field, coefficient)."""
    bn, un = "bpe_native", "unigram_native"
    q = {"G": _terms((bn, "CE", 1), (un, "CE", -1))}
    for r in RULES:
        br, ur = f"bpe_{r}", f"unigram_{r}"
        q[f"b1_{r}"] = _terms((bn, "CE", 1), (br, "CE", -1))
        q[f"vocab_{r}"] = _terms((br, "CE", 1), (ur, "CE", -1))
        q[f"b3_{r}"] = _terms((ur, "CE", 1), (un, "CE", -1))
        q[f"seg_{r}"] = q[f"b1_{r}"] + q[f"b3_{r}"]
    q["G_can"] = _terms((bn, "CE_canonical", 1), (un, "CE_canonical", -1))
    q["G_C"] = _terms((bn, "neglog2C", 1), (un, "neglog2C", -1))
    q["G_all"] = _terms((bn, "CE_all", 1), (un, "CE_all", -1))
    q["G_minus_Gall"] = _terms((bn, "CE", 1), (un, "CE", -1), (bn, "CE_all", -1), (un, "CE_all", 1))
    q["gain_bpe"] = _terms((bn, "CE", 1), (bn, "CE_all", -1))
    q["gain_unigram"] = _terms((un, "CE", 1), (un, "CE_all", -1))
    return q


QUANTITIES = quantity_definitions()
KN_ONLY = {"G_can", "G_C", "G_all", "G_minus_Gall", "gain_bpe", "gain_unigram"}
LOSS_OF = {"CE": "doc_loss", "CE_all": "doc_loss_all"}


def contrast(points: dict, terms) -> float | None:
    total = 0.0
    for cond, field, coef in terms:
        p = points.get(cond)
        if p is None or p.get(field) is None:
            return None
        total += coef * p[field]
    return total


def contrast_loss(points: dict, terms) -> np.ndarray | None:
    total = None
    for cond, field, coef in terms:
        p = points.get(cond)
        v = None if p is None or field not in LOSS_OF else p.get(LOSS_OF[field])
        if v is None:
            return None
        total = coef * v if total is None else total + coef * v
    return total


# ---------------------------------------------------------------- loading

def clean(v):
    """NaN -> None, numpy scalars -> python."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def read_rows(rawdir: Path) -> dict:
    """Last row per (corpus, rep, type, smoothing, condition, V_req, n)."""
    rows = {}
    files = [f for p in "ABCD" for f in sorted(rawdir.glob(f"{p}_*_r*.jsonl"))]
    for f in files:
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(f"ignoring truncated row in {f.name}")
                continue
            if r.get("type") not in ("grid", "marginal"):
                continue
            key = (r["corpus"], int(r["rep"]), r["type"], r.get("smoothing", "kn"), r["condition"],
                   int(r["V_req"]), int(r["n"]))
            rows[key] = r
    return rows


def to_point(row: dict) -> dict:
    p = {k: row.get(k) for k in ("corpus", "rep", "smoothing", "condition", "V", "V_req", "n", "S", "CE", "CE_dev",
                                 "CE_canonical", "CE_all")}
    C = row.get("C")
    p["neglog2C"] = -math.log2(C) if C is not None and C > 0 else None
    for k in VECTORS + ["doc_words", "doc_ids"]:
        p[k] = None if row.get(k) is None else np.asarray(row[k], float if k in VECTORS else np.int64)
    return p


def build_points(rows: dict) -> dict:
    """(corpus, rep, smoothing, condition, n, V_req) -> point, with marginal rows merged into KN native rows."""
    points = {}
    for (corpus, rep, typ, smoothing, cond, V, n), r in rows.items():
        if typ != "grid":
            continue
        p = to_point(r)
        if cond == "char":
            p["CE_all"], p["doc_loss_all"] = p["CE"], p["doc_loss"]
        elif smoothing == "kn":
            m = rows.get((corpus, rep, "marginal", "kn", cond, V, n))
            if m is not None:
                assert np.array_equal(p["doc_ids"], m["doc_ids"]), "marginal/grid document mismatch"
                p["CE_all"] = m["CE_all"]
                p["doc_loss_all"] = np.asarray(m["doc_loss_all"], float)
        points[(corpus, rep, smoothing, cond, n, V)] = p
    return points


def write_grid_csv(rows: dict, outdir: Path):
    out = []
    marg = {(k[0], k[1], k[4], k[5], k[6]): r for k, r in rows.items() if k[2] == "marginal"}
    for k, r in rows.items():
        if k[2] != "grid":
            continue
        d = {c: v for c, v in r.items() if not isinstance(v, (list, dict))}
        d["discounts"] = json.dumps(r.get("discounts"))
        d["on_bound"] = json.dumps(r.get("on_bound"))
        d.update({f"seg_{c}": v for c, v in (r.get("seg_stats") or {}).items()})
        m = marg.get((k[0], k[1], k[4], k[5], k[6])) if k[3] == "kn" else None
        for c in ("CE_all", "CE_all_dev", "min_gain_bits"):
            d[c] = m.get(c) if m else None
        if r["condition"] == "char":
            d["CE_all"] = r["CE"]
        out.append(d)
    pd.DataFrame(out).to_csv(outdir / "grid.csv", index=False)


# ---------------------------------------------------------------- matched size

def match_size(series: list[dict], budget: float) -> dict:
    """Interpolate at model size `budget` on ln S between neighbouring V_req. Never extrapolates."""
    pts = sorted(series, key=lambda p: p["V_req"])
    found = []
    for lo, hi in zip(pts, pts[1:]):
        if (lo["S"] - budget) * (hi["S"] - budget) > 0:
            continue
        w = 0.0 if lo["S"] == hi["S"] else (math.log(budget) - math.log(lo["S"])) / (
            math.log(hi["S"]) - math.log(lo["S"]))
        c = {"V_lo": lo["V_req"], "V_hi": hi["V_req"], "w": w, "lo": lo, "hi": hi}
        for k in INTERP + VECTORS:
            a, b = lo.get(k), hi.get(k)
            if w == 0.0:
                c[k] = a
            elif w == 1.0:
                c[k] = b
            else:
                c[k] = None if a is None or b is None else (1 - w) * a + w * b
        c["doc_words"], c["doc_ids"] = lo.get("doc_words"), lo.get("doc_ids")
        # a node hit exactly appears in both adjacent pairs: count it once
        node = lo["V_req"] if w == 0.0 else hi["V_req"] if w == 1.0 else None
        if node is None or all(f.get("node") != node for f in found):
            c["node"] = node
            found.append(c)
    if not found:
        return {"status": "not reached", "n_crossings": 0}
    best = min(found, key=lambda c: c["CE_dev"])
    others = [{"V_lo": c["V_lo"], "V_hi": c["V_hi"], "w": c["w"], "CE_dev": c["CE_dev"]}
              for c in found if c is not best]
    return {**best, "status": "reached", "n_crossings": len(found), "other_crossings": others}


def matched_sizes(points: dict) -> dict:
    """(corpus, rep, smoothing, condition, n, budget) -> match_size result."""
    series = {}
    for (corpus, rep, smoothing, cond, n, _), p in points.items():
        if cond != "char" and n in MATCH_ORDERS:
            series.setdefault((corpus, rep, smoothing, cond, n), []).append(p)
    return {(*k, B): match_size(v, B) for k, v in series.items() for B in BUDGETS}


def write_matched_csv(matched: dict, outdir: Path):
    out = []
    for (corpus, rep, smoothing, cond, n, B), m in sorted(matched.items()):
        d = {"corpus": corpus, "rep": rep, "smoothing": smoothing, "condition": cond, "n": n, "budget": B,
             "status": m["status"], **{k: m.get(k) for k in ("V_lo", "V_hi", "w")}, "n_crossings": m["n_crossings"],
             "other_crossings": json.dumps(m.get("other_crossings", []))}
        d.update({k: m.get(k) for k in INTERP})
        d["exploratory"] = "true" if B in EXPLORATORY_BUDGETS else "false"
        out.append(d)
    cols = ["corpus", "rep", "smoothing", "condition", "n", "budget", "status", "V_lo", "V_hi", "w", "n_crossings",
            "other_crossings", *INTERP, "exploratory"]
    pd.DataFrame(out, columns=cols).to_csv(outdir / "matched_size.csv", index=False)


# ---------------------------------------------------------------- interpolation robustness

def pchip_size(series: list[dict], budget: float, field: str) -> float | None:
    """PCHIP of `field` on ln S over the whole V grid; None unless S is strictly increasing and covers `budget`."""
    pts = sorted(series, key=lambda p: p["V_req"])
    S = np.array([p["S"] for p in pts], float)
    y = [p.get(field) for p in pts]
    if len(pts) < 2 or any(v is None for v in y) or not np.all(np.diff(S) > 0) or not S[0] <= budget <= S[-1]:
        return None
    return float(PchipInterpolator(np.log(S), np.array(y, float))(math.log(budget)))


def interpolation_robustness(points: dict, matched: dict) -> pd.DataFrame:
    """KN matched-size contrasts, linear against PCHIP, averaged over the replicates that have both."""
    series = {}
    for (corpus, rep, smoothing, cond, n, _), p in points.items():
        if smoothing == "kn" and cond != "char" and n in MATCH_ORDERS:
            series.setdefault((corpus, rep, cond, n), []).append(p)
    linear, smooth = {}, {}
    for (corpus, rep, cond, n), v in series.items():
        for B in BUDGETS:
            m = matched[(corpus, rep, "kn", cond, n, B)]
            key = (corpus, n, B, rep)
            linear.setdefault(key, {})
            smooth.setdefault(key, {})
            if m["status"] == "reached":
                linear[key][cond] = m
                smooth[key][cond] = {f: pchip_size(v, B, f) for f in ("CE", "CE_all")}
    out = []
    for corpus, n, B in sorted({k[:3] for k in linear}):
        reps = sorted(k[3] for k in linear if k[:3] == (corpus, n, B))
        for q in ROBUSTNESS_QUANTITIES:
            pairs = [(contrast(linear[(corpus, n, B, r)], QUANTITIES[q]),
                      contrast(smooth[(corpus, n, B, r)], QUANTITIES[q])) for r in reps]
            both = [(a, b) for a, b in pairs if a is not None and b is not None]
            lin = [a for a, _ in both] or [a for a, _ in pairs if a is not None]
            mean_lin = float(np.mean(lin)) if lin else None
            mean_p = float(np.mean([b for _, b in both])) if both else None
            out.append(dict(corpus=corpus, n=n, budget=B, quantity=q, k=len(both), mean_linear=mean_lin,
                            mean_pchip=mean_p, diff=mean_p - mean_lin if both else None))
    cols = ["corpus", "n", "budget", "quantity", "k", "mean_linear", "mean_pchip", "diff"]
    return pd.DataFrame(out, columns=cols)


def pchip_check(robust: pd.DataFrame) -> dict:
    d = [abs(r.diff) for r in robust.itertuples() if (r.n, r.budget) in PRIMARY and r.k > 0]
    value = float(max(d)) if d else None
    return check("pchip_vs_linear_max_abs_diff_primary", value, PCHIP_LIMIT,
                 None if value is None else value <= PCHIP_LIMIT)


# ---------------------------------------------------------------- contrasts

def build_cells(points: dict, matched: dict) -> dict:
    """(corpus, comparison, n, budget_or_V, smoothing) -> {rep: {condition: point}}."""
    cells = {}
    for (corpus, rep, smoothing, cond, n, B), m in matched.items():
        cell = cells.setdefault((corpus, "matched_size", n, B, smoothing), {}).setdefault(rep, {})
        if m["status"] == "reached":
            cell[cond] = m
    for (corpus, rep, smoothing, cond, n, V), p in points.items():
        if cond != "char":
            cells.setdefault((corpus, "equal_V", n, V, smoothing), {}).setdefault(rep, {})[cond] = p
    return cells


def cell_values(cells: dict) -> tuple[dict, float, float]:
    """(cell, quantity) -> {rep: value}; also the maximum identity errors."""
    values, err_dec, err_can = {}, None, None
    for key, reps in cells.items():
        for rep, pts in reps.items():
            vals = {}
            for q, terms in QUANTITIES.items():
                if key[4] != "kn" and q in KN_ONLY:
                    continue
                vals[q] = contrast(pts, terms)
                if vals[q] is not None:
                    values.setdefault((key, q), {})[rep] = vals[q]
            G = vals.get("G")
            for r in RULES:
                v, s = vals.get(f"vocab_{r}"), vals.get(f"seg_{r}")
                if None not in (G, v, s):
                    e = abs(v + s - G)
                    assert e < 1e-9, f"decomposition identity broken at {key} rep {rep}: {e}"
                    err_dec = max(e, err_dec or 0.0)
            if None not in (G, vals.get("G_can"), vals.get("G_C")):
                e = abs(vals["G_can"] + vals["G_C"] - G)
                assert e < 1e-9, f"canonical identity broken at {key} rep {rep}: {e}"
                err_can = max(e, err_can or 0.0)
    return values, err_dec, err_can


# ---------------------------------------------------------------- inference

def summarise(x) -> dict:
    x = np.asarray(list(x), float)
    k = len(x)
    out = {"k": k, "mean": float(x.mean()) if k else None, "sd": None, "ci95_lo": None, "ci95_hi": None,
           "ci90_lo": None, "ci90_hi": None, "n_majority": int(max((x > 0).sum(), (x < 0).sum())) if k else 0,
           "p": None}
    if k < 2:
        return out
    sd = float(x.std(ddof=1))
    se = sd / math.sqrt(k)
    out["sd"] = sd
    for level, name in ((0.95, "95"), (0.90, "90")):
        h = float(stats.t.ppf(0.5 + level / 2, k - 1)) * se
        out[f"ci{name}_lo"], out[f"ci{name}_hi"] = out["mean"] - h, out["mean"] + h
    out["p"] = float(2 * stats.t.sf(abs(out["mean"] / se), k - 1)) if se > 0 else (1.0 if out["mean"] == 0 else 0.0)
    return out


def holm(pvalues: list) -> list:
    """Holm step-down adjusted p. Missing p (None) stays None but still counts in the family size."""
    m = len(pvalues)
    order = sorted((i for i in range(m) if pvalues[i] is not None), key=lambda i: pvalues[i])
    out, running = [None] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        out[i] = running
    return out


def direction(quantity: str, mean: float) -> str:
    pos = mean > 0
    if quantity in ("G", "G_all", "G_can"):
        return "unigram tokenizer better" if pos else "BPE better"
    if quantity == "G_minus_Gall":
        return "BPE gains more from marginal scoring" if pos else "unigram tokenizer gains more"
    return "favours unigram" if pos else "favours BPE"


def verdict(quantity: str, s: dict, primary: bool, p_holm) -> str | None:
    if quantity.startswith("gain_"):
        return None
    if s["ci90_lo"] is None:
        return "undecided"
    if s["ci90_lo"] >= -MARGIN and s["ci90_hi"] <= MARGIN:
        return "equivalent"
    if primary:
        sig = p_holm is not None and p_holm < 0.05
    else:
        sig = s["ci95_lo"] > 0 or s["ci95_hi"] < 0
    return direction(quantity, s["mean"]) if sig else "undecided"


def is_primary(comparison, n, x, smoothing) -> bool:
    return comparison == "matched_size" and smoothing == "kn" and (n, x) in PRIMARY


def inference(values: dict, corpora: list) -> list[dict]:
    recs = {}
    for (key, q), reps in values.items():
        corpus, comparison, n, x, smoothing = key
        recs[(corpus, comparison, n, x, q, smoothing)] = {
            "corpus": corpus, "comparison": comparison, "n": n, "budget_or_V": x, "quantity": q,
            "smoothing": smoothing, "primary": is_primary(comparison, n, x, smoothing),
            "replicates": {str(r): reps[r] for r in sorted(reps)}, **summarise([reps[r] for r in sorted(reps)]),
            "p_holm": None, "boot_lo": None, "boot_hi": None, "wb_mean": None, "wb_check": None}
    for corpus in corpora:
        family = [recs.get((corpus, "matched_size", n, B, q, "kn")) for n, B in PRIMARY for q in PRIMARY_QUANTITIES]
        for rec, adj in zip(family, holm([None if r is None else r["p"] for r in family])):
            if rec is not None:
                rec["p_holm"] = adj
    for k, rec in recs.items():
        q = rec["quantity"]
        rec["primary_test"] = rec["primary"] and q in PRIMARY_QUANTITIES
        rec["verdict"] = verdict(q, rec, rec["primary_test"], rec["p_holm"])
        wb = recs.get((*k[:5], "wb"))
        if rec["smoothing"] == "kn":
            rec["wb_mean"] = None if wb is None else wb["mean"]
            if rec["primary"] and q in ("G", "vocab_viterbi", "seg_viterbi", "G_minus_Gall", "G_all"):
                if wb is None or q in ("G_minus_Gall", "G_all"):
                    rec["wb_check"] = "not available"
                elif wb["mean"] * rec["mean"] < 0:
                    rec["wb_check"] = "opposite sign"
                    rec["verdict"] = "undecided (smoothing-dependent)"
                else:
                    rec["wb_check"] = "same sign"
    return [recs[k] for k in sorted(recs, key=lambda t: tuple(map(str, t)))]


def attribution(by_key: dict) -> list[dict]:
    out = []
    for corpus, n, B in sorted({(k[0], k[2], k[3]) for k in by_key if k[1] == "matched_size" and k[5] == "kn"}):
        def get(q):
            return by_key.get((corpus, "matched_size", n, B, q, "kn"))
        G = get("G")
        if G is None or B in EXPLORATORY_BUDGETS:
            continue
        row = {"corpus": corpus, "n": n, "budget": B, "primary": (n, B) in PRIMARY, "mean_G": G["mean"]}
        stands = {}
        for r in RULES:
            v, s = get(f"vocab_{r}"), get(f"seg_{r}")
            if v is None or s is None:
                continue
            stands[r] = abs(v["mean"]) > abs(s["mean"])
            usable = abs(G["mean"]) > MARGIN
            row[f"mean_vocab_{r}"], row[f"mean_seg_{r}"] = v["mean"], s["mean"]
            row[f"larger_term_{r}"] = "vocabulary" if stands[r] else "segmentation_rule"
            row[f"share_{r}"] = v["mean"] / G["mean"] if usable else None
            row[f"share_per_replicate_{r}"] = {
                rep: (val / G["replicates"][rep] if G["replicates"].get(rep) else None)
                for rep, val in v["replicates"].items()}
        row["attribution_stands"] = (stands["viterbi"] == stands["longest"]) if len(stands) == 2 else None
        ga = get("G_all")
        row["removed_fraction"] = (1 - ga["mean"] / G["mean"]) if ga and abs(G["mean"]) > MARGIN else None
        out.append(row)
    return out


# ---------------------------------------------------------------- bootstrap

def bootstrap(cells: dict, values: dict) -> tuple[dict, float | None]:
    """(cell, quantity) -> (lo, hi): paired document bootstrap, same draws for all contrasts of a corpus/replicate."""
    draws, boot_sum, count, result = {}, {}, {}, {}
    max_err = None
    for key, reps in cells.items():
        corpus = key[0]
        for rep, pts in sorted(reps.items()):
            for q, terms in QUANTITIES.items():
                if (key, q) not in values or rep not in values[(key, q)] or q in ("G_can", "G_C", "gain_bpe",
                                                                                  "gain_unigram"):
                    continue
                delta = contrast_loss(pts, terms)
                if delta is None:
                    continue
                ref = pts[terms[0][0]]
                words = ref["doc_words"].astype(float)
                for cond, _, _ in terms:
                    assert np.array_equal(pts[cond]["doc_ids"], ref["doc_ids"]), "documents differ across conditions"
                if (corpus, rep) not in draws:
                    D = len(words)
                    rng = np.random.default_rng([BOOT_SEED, zlib.crc32(corpus.encode()), rep])
                    idx = rng.integers(0, D, (N_BOOT, D))
                    m = np.zeros((N_BOOT, D))
                    np.add.at(m, (np.arange(N_BOOT)[:, None], idx), 1.0)
                    draws[(corpus, rep)] = (ref["doc_ids"], m)
                ids, m = draws[(corpus, rep)]
                assert np.array_equal(ids, ref["doc_ids"]), "documents differ within a replicate"
                err = abs(delta.sum() / words.sum() - values[(key, q)][rep])
                max_err = max(err, max_err or 0.0)
                b = (m @ delta) / (m @ words)
                boot_sum[(key, q)] = boot_sum.get((key, q), 0.0) + b
                count[(key, q)] = count.get((key, q), 0) + 1
    for (key, q), total in boot_sum.items():
        if count[(key, q)] != len(values[(key, q)]):
            continue
        result[(key, q)] = tuple(float(v) for v in np.percentile(total / count[(key, q)], [2.5, 97.5]))
    for (key, q) in list(result):
        if q == "G" and (key, "G_can") in values and set(values[(key, "G_C")]) == set(values[(key, "G")]):
            shift = -float(np.mean(list(values[(key, "G_C")].values())))
            result[(key, "G_can")] = tuple(v + shift for v in result[(key, q)])
    if max_err is not None:
        assert max_err <= 1e-6, f"bootstrap point estimate differs from replicate contrast by {max_err}"
    return result, max_err


# ---------------------------------------------------------------- yardsticks

def yardsticks(points: dict, matched: dict) -> pd.DataFrame:
    out = []

    def add(kind, corpus, condition, smoothing, n=None, budget=None, V=None, name="value", value=None, rep=None):
        if value is not None:
            out.append(dict(kind=kind, corpus=corpus, condition=condition, smoothing=smoothing, n=n, budget=budget,
                            V=V, name=name, value=value, rep=rep))

    for (corpus, rep, sm, cond, n, B), m in matched.items():
        if m["status"] != "reached":
            continue
        lo, hi = m["lo"], m["hi"]
        if hi["S"] != lo["S"]:
            add("slope_per_doubling", corpus, cond, sm, n=n, budget=B,
                value=(hi["CE"] - lo["CE"]) / math.log2(hi["S"] / lo["S"]), rep=rep)
        m3 = matched.get((corpus, rep, sm, cond, 3, B))
        if n == 2 and m3 and m3["status"] == "reached":
            add("gain_order2_to_3_equal_budget", corpus, cond, sm, budget=B, value=m["CE"] - m3["CE"], rep=rep)
    for (corpus, rep, sm, cond, n, V), p in points.items():
        if cond == "char":
            add("char_baseline", corpus, cond, sm, n=n, name="CE", value=p["CE"], rep=rep)
            add("char_baseline", corpus, cond, sm, n=n, name="S", value=p["S"], rep=rep)
        elif n == 2 and (corpus, rep, sm, cond, 3, V) in points:
            add("gain_order2_to_3_equal_V", corpus, cond, sm, V=V,
                value=p["CE"] - points[(corpus, rep, sm, cond, 3, V)]["CE"], rep=rep)
    cols = ["kind", "corpus", "condition", "smoothing", "n", "budget", "V", "name"]
    df = pd.DataFrame(out, columns=cols + ["value", "rep"])
    return df


def seg_yardsticks(rows: dict) -> pd.DataFrame:
    seen = {}
    for k, r in rows.items():
        if k[2] == "grid" and r.get("seg_stats") and r["condition"] != "char":
            seen[(k[0], k[1], k[4], k[5])] = r["seg_stats"]
    return pd.DataFrame([dict(kind="segmentation", corpus=c, condition=cond, smoothing=None, n=None, budget=None,
                              V=V, name=name, value=val, rep=rep)
                         for (c, rep, cond, V), s in seen.items() for name, val in s.items()])


def write_yardsticks(points, matched, rows, outdir: Path):
    parts = [d for d in (yardsticks(points, matched), seg_yardsticks(rows)) if len(d)]
    cols = ["kind", "corpus", "condition", "smoothing", "n", "budget", "V", "name"]
    if not parts:
        pd.DataFrame(columns=cols + ["value", "n_reps"]).to_csv(outdir / "yardsticks.csv", index=False)
        return
    df = pd.concat(parts, ignore_index=True)
    g = df.groupby(cols, dropna=False)["value"].agg(value="mean", n_reps="count").reset_index()
    g.to_csv(outdir / "yardsticks.csv", index=False)


# ---------------------------------------------------------------- predictions

def check_frozen():
    frozen, sha = ROOT / "results/predictions_frozen.md", ROOT / "results/predictions_frozen.sha256"
    if not (frozen.exists() and sha.exists()
            and hashlib.sha256(frozen.read_bytes()).hexdigest() == sha.read_text().split()[0]):
        logger.error("predictions_frozen.md is missing or its sha256 does not match; refusing to run")
        sys.exit(2)


def predictions(by_key: dict, corpora: list) -> dict:
    def get(corpus, n, B, q, comparison="matched_size"):
        return by_key.get((corpus, comparison, n, B, q, "kn"))

    out = {"P1": {}, "P2": {}}
    for c in corpora:
        G = get(c, 2, 50000, "G")
        vv, vl = get(c, 2, 50000, "vocab_viterbi"), get(c, 2, 50000, "vocab_longest")
        if G is None or vv is None or vl is None:
            out["P1"][c] = {"outcome": "not available"}
        else:
            shares = {r: (v / G["replicates"][r] if G["replicates"].get(r) else None)
                      for r, v in vv["replicates"].items()}
            k = len(shares)
            need = math.ceil(0.8 * k)
            n_ok = sum(s is not None and s >= 0.70 for s in shares.values())
            rv = vv["mean"] / G["mean"] if G["mean"] else None
            rl = vl["mean"] / G["mean"] if G["mean"] else None
            if abs(G["mean"]) <= MARGIN:
                outcome = "not testable"
            else:
                outcome = "holds" if rv >= 0.70 and rl >= 0.70 and n_ok >= need else "fails"
            out["P1"][c] = {"outcome": outcome, "mean_G": G["mean"], "mean_vocab_viterbi": vv["mean"],
                            "mean_vocab_longest": vl["mean"], "ratio_viterbi": rv, "ratio_longest": rl,
                            "share_viterbi_per_replicate": shares, "n_replicates": k,
                            "n_replicates_share_ge_0.70": n_ok, "n_required": need}
        cells = {}
        for n, B in PRIMARY:
            G, gc, gcan = (get(c, n, B, q) for q in ("G", "G_C", "G_can"))
            if G is None or gc is None or gcan is None:
                continue
            d = -gc["mean"]
            cells[f"n{n}_S{B}"] = {
                "mean_neg_G_C": d, "mean_G": G["mean"], "mean_G_can": gcan["mean"], "positive": d > 0,
                "within_0.02_0.04": (0.02 <= d <= 0.04) if n == 2 else None,
                "canonical_widens_lead": (gcan["mean"] > G["mean"]) if G["mean"] > 0 else None}
        if not cells:
            out["P2"][c] = {"outcome": "not available", "cells": cells}
            continue
        parts = {"positive_at_all_reached": all(v["positive"] for v in cells.values()),
                 "within_range_at_order2": all(v["within_0.02_0.04"] for v in cells.values()
                                               if v["within_0.02_0.04"] is not None),
                 "canonical_widens_where_unigram_better": all(
                     v["canonical_widens_lead"] for v in cells.values() if v["canonical_widens_lead"] is not None)}
        # a failed part fails the prediction; a budget that no model size reaches leaves it only partly tested
        if not all(parts.values()):
            outcome = "fails"
        elif len(cells) == len(PRIMARY):
            outcome = "holds"
        else:
            outcome = f"holds on the {len(cells)} reached budgets (not tested at the others)"
        out["P2"][c] = {"outcome": outcome, "budgets_tested": len(cells), **parts, "cells": cells}

    def inside(r):
        return r["ci90_lo"] is not None and r["ci90_lo"] >= -MARGIN and r["ci90_hi"] <= MARGIN

    rival = {}
    all_ok = set(corpora) >= set(CORPORA)
    any_outside = False
    for c in corpora:
        prim = [get(c, n, B, "G_all") for n, B in PRIMARY]
        eq = [r for k, r in by_key.items()
              if k[0] == c and k[1] == "equal_V" and k[4] == "G_all" and k[2] in (2, 3)]
        n_prim = sum(r is not None and inside(r) for r in prim)
        n_eq = sum(inside(r) for r in eq)
        rival[c] = {"primary_inside": n_prim, "primary_total": len(PRIMARY),
                    "primary_available": sum(r is not None for r in prim), "equal_V_inside": n_eq,
                    "equal_V_total": len(eq)}
        all_ok &= n_prim == len(PRIMARY) and len(eq) > 0 and n_eq == len(eq)
        any_outside |= n_prim < sum(r is not None for r in prim) or n_eq < len(eq)
    outcome = "supported" if all_ok else "not supported" if any_outside else "not testable"
    out["rival"] = {"outcome": outcome, "cells_inside": rival}
    return out


# ---------------------------------------------------------------- checks

def check(name, value, limit, passed):
    return {"name": name, "value": value, "limit": limit, "pass": None if passed is None else bool(passed)}


def load_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def analysis_checks(rows, points, matched, errs, args, rawdir: Path, outdir: Path) -> list[dict]:
    err_dec, err_can, err_boot = errs
    C = [check("decomposition_identity_max_error", err_dec, 1e-9, None if err_dec is None else err_dec <= 1e-9),
         check("canonical_identity_max_error", err_can, 1e-9, None if err_can is None else err_can <= 1e-9),
         check("bootstrap_point_estimate_max_error", err_boot, 1e-6,
               None if err_boot is None else err_boot <= 1e-6)]
    mg = [r["min_gain_bits"] for k, r in rows.items() if k[2] == "marginal"]
    C.append(check("marginal_min_gain_bits", min(mg) if mg else None, -1.5e-12,
                   min(mg) >= -1.5e-12 if mg else None))
    grid = {k: r for k, r in rows.items() if k[2] == "grid"}
    kn = [r for k, r in grid.items() if k[3] == "kn"]
    d = [r["CE_dev"] - r["ce_dev_start"] for r in kn if r.get("ce_dev_start") is not None]
    C.append(check("kn_dev_minus_start_max", max(d) if d else None, 1e-9, max(d) <= 1e-9 if d else None))
    d = [r["CE_dev"] - grid[(*k[:3], "wb", *k[4:])]["CE_dev"] for k, r in grid.items()
         if k[3] == "kn" and (*k[:3], "wb", *k[4:]) in grid]
    C.append(check("kn_minus_wb_dev_max", max(d) if d else None, 0.05, max(d) <= 0.05 if d else None))
    C.append(check("rows_with_discount_on_bound", sum(bool(r.get("on_bound")) for r in kn), None, None))
    C.append(check("rows_with_powell_fallback", sum("powell" in str(r.get("optimiser", "")).lower() for r in kn),
                   None, None))
    C.append(check("total_capped_samples", sum(int(r.get("n_capped") or 0) for r in kn), None, None))
    nr = not_reached_primary(matched)
    C.append(check("primary_not_reached", len(nr), 0, len(nr) == 0))
    C.append(check("multiple_crossings_count", sum(m["n_crossings"] > 1 for k, m in matched.items() if k[5] not in EXPLORATORY_BUDGETS), None, None))

    V = [int(v) for v in args.expected_V.split(",")]
    per_grid = [(c, v, n, s) for c in CONDITIONS for v in V for n in (1, 2, 3) for s in SMOOTHINGS]
    per_grid += [("char", None, n, s) for n in range(1, 8) for s in SMOOTHINGS]
    have = {(k[0], k[1], k[4], None if k[4] == "char" else k[5], k[6], k[3]) for k in grid}
    havem = {(k[0], k[1], k[4], k[5], k[6]) for k in rows if k[2] == "marginal"}
    units = sorted({(k[0], k[1]) for k in rows})
    present = sum((*u, *e) in have for u in units for e in per_grid)
    presentm = sum((*u, c, v, n) in havem for u in units for c in ("bpe_native", "unigram_native") for v in V
                   for n in (1, 2, 3))
    exp, expm = len(per_grid) * args.expected_units, 6 * len(V) * args.expected_units
    C.append(check("grid_rows_present", present, exp, present >= exp))
    C.append(check("marginal_rows_present", presentm, expm, presentm >= expm))

    ref = load_json((outdir if outdir == ROOT / "results" else rawdir) / "reference_cells.json")
    expected = {1: (17.3, None), 2: (13.55, 50000), 3: (11.75, 210000)}
    for kind in ("bpe", "unigram"):
        for n, (ce, S) in expected.items():
            cell = next((c for c in (ref or {}).get("cells", [])
                         if c["condition"] == f"{kind}_native" and c["n"] == n), None)
            v = None if cell is None else cell["CE"]
            C.append(check(f"pilot_CE_{kind}_order{n}", v, f"{ce} +- 0.5",
                           None if v is None else abs(v - ce) <= 0.5))
            if S:
                v = None if cell is None else cell["S"]
                C.append(check(f"pilot_S_{kind}_order{n}", v, f"{S} +- 20%",
                               None if v is None else abs(v / S - 1) <= 0.2))
    return C


def merged_checks(own: list, rawdir: Path) -> list[dict]:
    C = list(own)
    for f in sorted((ROOT / "results").glob("checks_*.json")):
        if f.name != "checks_analysis.json":
            C.extend(load_json(f))
    pair = load_json(ROOT / "results/pair_test.json" if rawdir == ROOT / "results/raw" else rawdir / "pair_test.json")
    if pair:
        for V, r in pair.get("sizes", {}).items():
            for k in ("a_failures", "b_disagreements"):
                C.append(check(f"pair_test_V{V}_{k}", r[k], 0, r[k] == 0))
        for name, r in pair.get("exact_vs_sampled", {}).items():
            C.append(check(f"exact_vs_sampled_{name}_abs_diff_over_se", r["abs_diff_over_se"], 3,
                           r["abs_diff_over_se"] <= 3))
    sens = load_json(rawdir / "pall_sensitivity.json")
    if sens:
        C.append(check("pall_sensitivity_max_abs_change_G", sens["max_abs_change_G"], 0.005,
                       sens["max_abs_change_G"] <= 0.005))
    return C


def not_reached_primary(matched: dict) -> list[dict]:
    return [{"corpus": k[0], "rep": k[1], "condition": k[3], "n": k[4], "budget": k[5]}
            for k, m in sorted(matched.items())
            if k[2] == "kn" and (k[4], k[5]) in PRIMARY and m["status"] != "reached"]


# ---------------------------------------------------------------- figures

COLORS = None


def color_map() -> dict:
    # hex values of the figure skill's colourblind-safe (Okabe-Ito) palette, read in a subprocess
    try:
        r = subprocess.run([sys.executable, "-c", "import sys, json; sys.path.insert(0, sys.argv[1]); "
                            "from chart_style import PALETTE; print(json.dumps(list(PALETTE)))",
                            str(Path(CHART_GEN).parent)], capture_output=True, text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError) as e:
        # the figure renderer is external to this repository: tables and method_out.json are still written without it
        logger.warning(f"figure renderer not available, figures will be skipped: {e}")
        return {}
    palette = json.loads(r.stdout.strip().splitlines()[-1])
    names = [["BPE", "G (one segmentation)", "G"], ["Unigram", "Vocabulary term", "G (canonical)"],
             ["BPE, Viterbi", "Segmentation-rule term", "G (all segmentations)"], ["Unigram, Viterbi"]]
    return {n: palette[i] for i, group in enumerate(names) for n in group}


def figures(points: dict, by_key: dict, corpora: list, figdir: Path):
    specdir = figdir / "specs"
    specdir.mkdir(parents=True, exist_ok=True)
    try:
        cmap = color_map()
    except Exception as e:  # figures must never abort the analysis
        logger.error(f"palette unavailable, figures use default colours: {e}")
        cmap = None
    specs = {}

    panels = []
    labels = {"bpe_native": "BPE", "unigram_native": "Unigram", "bpe_viterbi": "BPE, Viterbi",
              "unigram_viterbi": "Unigram, Viterbi"}
    for c in corpora:
        for n in MATCH_ORDERS:
            series = []
            for cond, label in labels.items():
                by_V = {}
                for (corpus, _, sm, cd, order, V), p in points.items():
                    if (corpus, sm, cd, order) == (c, "kn", cond, n):
                        by_V.setdefault(V, []).append((p["S"], p["CE"]))
                if by_V:
                    xy = sorted(tuple(np.mean(v, axis=0).tolist()) for v in by_V.values())
                    series.append({"label": label, "x": [a for a, _ in xy], "values": [b for _, b in xy]})
            if series:
                # log x drawn as log10(S) on a linear axis: minor log tick labels collide in panel cells
                for item in series:
                    item["x"] = [math.log10(x) for x in item["x"]]
                panels.append({"type": "line", "title": f"{CORPORA.get(c, c)}, order {n}",
                               "xlabel": "log10 model size S", "ylabel": "CE (bits/word)", "series": series})
    if panels:
        specs["fig1_ce_vs_size"] = {"type": "panel", "title": "CE vs model size", "ncols": 2, "aspect": "4:3",
                                    "panels": panels}

    for name, quantities in (
            ("fig2_decomposition", {"G": "G", "vocab_viterbi": "Vocabulary term",
                                    "seg_viterbi": "Segmentation-rule term"}),
            ("fig3_scoring", {"G": "G (one segmentation)", "G_can": "G (canonical)",
                              "G_all": "G (all segmentations)"})):
        panels = []
        for c in corpora:
            cells = [(n, B) for n, B in PRIMARY
                     if all((c, "matched_size", n, B, q, "kn") in by_key for q in quantities)]
            if not cells:
                continue
            series = []
            for q, label in quantities.items():
                recs = [by_key[(c, "matched_size", n, B, q, "kn")] for n, B in cells]
                s = {"label": label, "values": [r["mean"] for r in recs]}
                if all(r["ci95_lo"] is not None for r in recs):
                    s["errors"] = [(r["ci95_hi"] - r["ci95_lo"]) / 2 for r in recs]
                series.append(s)
            panels.append({"type": "bar", "title": CORPORA.get(c, c), "ylabel": "Gap (bits/word)",
                           "categories": [f"order {n}, S={B // 1000}k" for n, B in cells], "series": series})
        if panels:
            specs[name] = {"type": "panel", "title": name, "ncols": 1, "aspect": "4:3", "panels": panels}

    for name, spec in specs.items():
        if cmap:
            spec["color_map"] = cmap
        path = specdir / f"{name}.json"
        path.write_text(json.dumps(spec, indent=1))
        try:
            r = subprocess.run([sys.executable, CHART_GEN, "--spec", str(path), "--out", str(figdir / name)],
                               capture_output=True, text=True, timeout=180)
            if r.returncode:
                logger.error(f"figure {name} refused: {(r.stderr or r.stdout)[-800:]}")
            else:
                logger.info(f"figure {name} rendered")
        except (OSError, subprocess.TimeoutExpired) as e:
            logger.error(f"figure {name} failed: {e}")


# ---------------------------------------------------------------- method_out

def method_examples(points: dict, matched: dict, corpus: str) -> list[dict]:
    examples = []
    for rep in sorted({k[1] for k in points if k[0] == corpus}):
        cols, ids, words = {}, None, None

        def add(name, p, field):
            nonlocal ids, words
            if p is None or p.get(field) is None:
                return
            if ids is None:
                ids, words = p["doc_ids"], p["doc_words"]
            assert np.array_equal(ids, p["doc_ids"]), "documents differ across conditions"
            cols[name] = p[field] / words

        for n, B in PRIMARY:
            for cond in CONDITIONS:
                m = matched.get((corpus, rep, "kn", cond, n, B))
                if m and m["status"] == "reached":
                    add(f"predict_{cond}_n{n}_S{B}", m, "doc_loss")
                    if cond.endswith("native"):
                        add(f"predict_marginal_{cond.split('_')[0]}_n{n}_S{B}", m, "doc_loss_all")
        for k, p in points.items():
            if k[:4] == (corpus, rep, "kn", "char"):
                add(f"predict_character_baseline_n{k[4]}", p, "doc_loss")
        if ids is None:
            continue
        for i, (doc, w) in enumerate(zip(ids.tolist(), words.tolist())):
            ex = {"input": json.dumps({"corpus": corpus, "replicate": rep, "doc_id": doc, "n_words": w}),
                  "output": str(w), "metadata_fold": rep}
            ex.update({name: str(round(float(v[i]), 6)) for name, v in sorted(cols.items())})
            examples.append(ex)
    return examples


def package_versions() -> dict:
    out = {"python": platform.python_version()}
    for p in ("numpy", "scipy", "numba", "sentencepiece", "pandas"):
        try:
            out[p] = importlib_metadata.version(p)
        except importlib_metadata.PackageNotFoundError:
            out[p] = None
    return out


# ---------------------------------------------------------------- main

def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=clean, allow_nan=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rawdir", default="results/raw")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--method-out", default="method_out.json")
    ap.add_argument("--expected-V", default="150,250,400,700,1200,2000,3500,6000")
    ap.add_argument("--expected-units", type=int, default=10)
    args = ap.parse_args()
    logger.remove()
    fmt = "{time:HH:mm:ss} | {level} | {message}"
    logger.add(sys.stderr, format=fmt)
    (ROOT / "logs").mkdir(exist_ok=True)
    logger.add(ROOT / "logs/analyze.log", format=fmt)
    check_frozen()
    rawdir, outdir, figdir = ((ROOT / p).resolve() for p in (args.rawdir, args.outdir, args.figdir))
    method_out = (ROOT / args.method_out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(rawdir)
    if not rows:
        logger.error(f"no rows in {rawdir}")
        sys.exit(1)
    points = build_points(rows)
    corpora = [c for c in CORPORA if any(k[0] == c for k in points)]
    logger.info(f"{len(rows)} rows, corpora {corpora}")
    write_grid_csv(rows, outdir)
    matched = matched_sizes(points)
    write_matched_csv(matched, outdir)
    cells = build_cells(points, matched)
    values, err_dec, err_can = cell_values(cells)
    records = inference(values, corpora)
    boot, err_boot = bootstrap(cells, values)
    by_key = {}
    for r in records:
        key = (r["corpus"], r["comparison"], r["n"], r["budget_or_V"], r["smoothing"])
        r["boot_lo"], r["boot_hi"] = boot.get((key, r["quantity"]), (None, None))
        by_key[(*key[:4], r["quantity"], r["smoothing"])] = r
    cols = ["corpus", "comparison", "n", "budget_or_V", "quantity", "smoothing", "primary", "primary_test", "k",
            "replicates", "mean", "sd", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi", "n_majority", "p", "p_holm",
            "boot_lo", "boot_hi", "verdict", "wb_mean", "wb_check", "exploratory"]
    pd.DataFrame([{**r, "replicates": json.dumps(r["replicates"]), "exploratory": "true" if (
        r["comparison"] == "matched_size" and r["budget_or_V"] in EXPLORATORY_BUDGETS) else "false"}
        for r in records], columns=cols).to_csv(
        outdir / "decomposition.csv", index=False)
    write_yardsticks(points, matched, rows, outdir)
    robust = interpolation_robustness(points, matched)
    robust.to_csv(outdir / "interpolation_robustness.csv", index=False, na_rep="not available")

    attr = attribution(by_key)
    pred = predictions(by_key, corpora)
    write_json(outdir / "prediction_outcomes.json", pred)
    own = analysis_checks(rows, points, matched, (err_dec, err_can, err_boot), args, rawdir, outdir)
    own.append(pchip_check(robust))
    write_json(outdir / "checks_analysis.json", own)
    checks = merged_checks(own, rawdir)
    figures(points, by_key, corpora, figdir)

    primary = [r for r in records if r["primary"]]
    datasets = [{"dataset": CORPORA[c], "examples": ex} for c in corpora
                if (ex := method_examples(points, matched, c))]
    desc = ROOT / "results/method_description.txt"
    summary_data = load_json(ROOT / "data/data_summary.json", {})
    grid = [r for k, r in rows.items() if k[2] == "grid"]
    meta = {
        "method_name": "tokenizer_gap_ngram_decomposition",
        "description": desc.read_text() if desc.exists() else "",
        "parameters": {"V_grid": sorted({r["V_req"] for r in grid if r["condition"] != "char"}),
                       "orders": sorted({r["n"] for r in grid if r["condition"] != "char"}), "budgets": BUDGETS,
                       "exploratory_budgets": EXPLORATORY_BUDGETS,
                       "n_samples": 100_000, "smoothing": list(SMOOTHINGS), "bootstrap_resamples": N_BOOT,
                       "bootstrap_seed": BOOT_SEED},
        "data_hashes": load_json(ROOT / "data/train_hashes.json", {}),
        "data_summary": summary_data,
        "versions": package_versions(),
        "primary_results": primary,
        "attribution": attr,
        "prediction_outcomes": pred,
        "checks": checks,
        "deviations": load_json(ROOT / "results/deviations.json", []),
        "matched_size_not_reached": not_reached_primary(matched),
    }
    write_json(method_out, {"metadata": meta, "datasets": datasets})

    keep = ("corpus", "n", "budget_or_V", "quantity", "k", "mean", "ci95_lo", "ci95_hi", "p_holm", "verdict")
    summary = {"primary": [{k: r[k] for k in keep} for r in primary], "attribution": attr, "predictions": pred,
               "checks_failed": [c for c in checks if c["pass"] is False]}
    write_json(outdir / "summary.json", summary)
    for r in primary:
        if r["quantity"] in ("G", "vocab_viterbi", "seg_viterbi", "G_can", "G_all", "G_minus_Gall"):
            logger.info(f"{r['corpus']} n={r['n']} S={r['budget_or_V']} {r['quantity']}: k={r['k']} "
                        f"mean={r['mean']:+.4f} {r['verdict']}")
    logger.info("predictions: " + json.dumps({p: {c: v.get("outcome") for c, v in pred[p].items()}
                                              for p in ("P1", "P2")}) + f" rival={pred['rival']['outcome']}")
    for c in summary["checks_failed"]:
        logger.info(f"check failed: {c['name']} limit={c['limit']} value={str(c['value'])[:120]}")
    logger.info(f"method_out {method_out.stat().st_size / 1e6:.2f} MB, "
                f"examples {sum(len(d['examples']) for d in datasets)}")


if __name__ == "__main__":
    main()
