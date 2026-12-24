"""Analysis stage: matched-size contrasts, yardsticks, figures and method_out.json (see SPEC.md).

Runs on partial results: a contrast with fewer than 5 usable replicates is 'incomplete', a pair of
vocabulary sizes is never interpolated across a missing grid V, and a missing unit is reported as
'missing_units', never as 'unattainable'.
"""
from __future__ import annotations

import config  # noqa: F401  -- must be first: pins the thread env vars

import argparse
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats

SMOOTHERS = ("kn", "wb")
TOKS = ("bpe", "unigram")
CORR = ("pear_seen", "pear_unseen", "spear_seen", "spear_unseen")
N_BOOT = 1000
EQ_MARGIN = 0.02
# Figure renderer (not part of this repository). Without CHART_GEN only the figure specs are written.
CHART_GEN = os.environ.get("CHART_GEN", "")
CHART_PYTHON = os.environ.get("CHART_PYTHON", sys.executable)
FIXED_HERE = [
    "Verdict precedence: equivalent (90% t interval inside [-0.02, +0.02] bits), then Holm-adjusted "
    "p < 0.05 (unigram tokenizer better / BPE better), else undecided; fewer than 5 replicates is incomplete.",
    "SentencePiece training rows are ordered alphabetically by the bare word.",
    "The bare <s> unigram is not counted in S (S+1 is also stored).",
    "Compressed size: LZMA (preset 6) of the newline-joined pieces followed by, per order, the stored n-grams "
    "sorted by symbol ids as uint16 ids plus a uint32 raw count.",
    "Lookup table: K = max(0, min(B - S3, training types)) most frequent words with probability c/(N+K); the "
    "escape mass goes to a Witten-Bell character trigram renormalised over words outside the table.",
    "Compressed-size budget: geometric mean over replicates and tokenizers of compressed bytes interpolated "
    "(linearly in ln S) at S = B; order 2 for the two smaller budgets, order 3 for the largest.",
    "Training-table sha256: sha256 of ''.join(word TAB count NEWLINE) over words sorted alphabetically, UTF-8.",
]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def crossings(points: Sequence[dict], grid: Sequence[int], target: float, key: str = "S") -> list[tuple]:
    """(lo, hi, a) for every neighbouring V pair whose size straddles target; points ordered by V.

    A pair with a configured grid V strictly between them (hence absent) is skipped.
    """
    out = []
    for lo, hi in zip(points, points[1:]):
        if any(lo["V"] < v < hi["V"] for v in grid):
            continue
        x0, x1 = lo[key], hi[key]
        if not (x0 > 0 and x1 > 0) or (x0 - target) * (x1 - target) > 0:
            continue
        a = 0.0 if x0 == x1 else (math.log(target) - math.log(x0)) / (math.log(x1) - math.log(x0))
        out.append((lo, hi, a))
    return out


def blend(parts: Sequence[tuple[dict, float]], field: str) -> float:
    return float(sum(w * p[field] for p, w in parts if w != 0.0))


def interpolation_self_test() -> float:
    """Max error of the interpolation function at S = B (must return the endpoint values)."""
    pts = [{"V": 1, "S": 100.0, "y": 3.25}, {"V": 2, "S": 250.0, "y": 2.5}, {"V": 3, "S": 900.0, "y": 1.75}]
    err = 0.0
    for p in pts:
        found = crossings(pts, [1, 2, 3], p["S"])
        if not found:
            return float("inf")
        for lo, hi, a in found:
            err = max(err, abs(blend([(lo, 1 - a), (hi, a)], "y") - p["y"]))
    if crossings(pts, [1, 2, 3], 50) or crossings([pts[0], pts[2]], [1, 2, 3], 500):
        return float("inf")  # extrapolated, or interpolated across a gap
    return err


def summarise(gaps: Sequence[float]) -> dict[str, float]:
    g = np.asarray(gaps, dtype=float)
    n = len(g)
    out = {k: float("nan") for k in ("mean_gap_bits", "sd_gap_bits", "ci95_low", "ci95_high", "ci90_low",
                                     "ci90_high", "t_test_p")}
    out["n_replicates"] = n
    out["n_replicates_with_sign_of_mean"] = 0
    if n == 0:
        return out
    m = float(g.mean())
    out["mean_gap_bits"] = m
    out["n_replicates_with_sign_of_mean"] = int((np.sign(g) == np.sign(m)).sum())
    if n >= 2:
        sd = float(g.std(ddof=1))
        se = sd / math.sqrt(n)
        out["sd_gap_bits"] = sd
        for level, tag in ((0.95, "95"), (0.90, "90")):
            h = float(stats.t.ppf(0.5 + level / 2, n - 1)) * se
            out[f"ci{tag}_low"], out[f"ci{tag}_high"] = m - h, m + h
        out["t_test_p"] = float(2 * stats.t.sf(abs(m) / se, n - 1)) if se > 0 else (0.0 if m != 0 else 1.0)
    return out


def holm(pvals: list[float], family: int) -> list[float]:
    """Holm-adjusted p values with a fixed family size (nan stays nan)."""
    out = [float("nan")] * len(pvals)
    order = sorted((i for i, p in enumerate(pvals) if p == p), key=lambda i: pvals[i])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (family - rank) * pvals[i]))
        out[i] = running
    return out


def verdict(s: dict, p_holm: float) -> str:
    if s["n_replicates"] < len(config.REPS):
        return "incomplete"
    if s["ci90_low"] >= -EQ_MARGIN and s["ci90_high"] <= EQ_MARGIN:
        if p_holm < 0.05:
            return f"equivalent (significant sign: {'unigram' if s['mean_gap_bits'] > 0 else 'BPE'} lower CE)"
        return "equivalent"
    if p_holm < 0.05:
        return "unigram tokenizer better" if s["mean_gap_bits"] > 0 else "BPE better"
    return "undecided"


def _mean(values: Sequence[float]) -> float:
    v = [x for x in values if x == x]
    return float(np.mean(v)) if v else float("nan")


# ---------------------------------------------------------------------------
# Unit store
# ---------------------------------------------------------------------------
class Store:
    """All units on disk; per-word arrays and test tables are read lazily."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.cfg = config.get_config(mode)
        self.paths = config.paths(mode)
        self.units: dict[tuple, dict] = {}  # (corpus, rep, tok, V, variant, interp_n)
        self._words: dict[tuple, pd.DataFrame] = {}
        skip = ("seg", "discounts", "discounts_init")
        for f in sorted(self.paths.UNITS.glob("*.npz")):
            pw = self.paths.PERWORD / f"{f.stem}.npy"
            try:
                if not pw.exists():
                    logger.warning(f"{f.stem}: per-word array missing, unit ignored")
                    continue
                with np.load(f, allow_pickle=False) as z:
                    u = {k: z[k] for k in z.files if k not in skip}
                m = json.loads(str(u.pop("meta")))
            except Exception as e:
                logger.warning(f"unreadable unit {f.name}: {e!r}")
                continue
            u.update(meta=m, path=f, perword_path=pw, orders=u["orders"].tolist())
            interp_n = u["orders"][0] if m["variant"] == "interp" else 0
            self.units[(m["corpus"], m["rep"], m["tok"], m["V_requested"], m["variant"], interp_n)] = u
        main = [u for k, u in self.units.items() if k[4] == "main" and k[2] != "char"]
        self.orders = sorted({n for u in main for n in u["orders"]}) or list(self.cfg.PIECE_ORDERS)
        logger.info(f"loaded {len(self.units)} units from {self.paths.UNITS}")
        if not main:
            raise SystemExit("no usable model units (per-word files under scratch/ missing?): run "
                             "`method.py units` first. Nothing was written.")

    def grid(self, variant: str) -> tuple[int, ...]:
        return self.cfg.TS_V if variant == "ts500k" else self.cfg.V_GRID

    def unit(self, corpus: str, rep: int, tok: str, V: int, variant: str = "main") -> dict | None:
        return self.units.get((corpus, rep, tok, V, variant, 0))

    def points(self, corpus: str, rep: int, tok: str, n: int, sm: str, variant: str) -> list[dict]:
        """One point per present unit of this series (midpoint V included), ordered by V."""
        s = SMOOTHERS.index(sm)
        keys = sorted(k for k in self.units if k[:3] == (corpus, rep, tok) and k[4] == variant)
        out = []
        for k in sorted(keys, key=lambda k: k[3]):
            u = self.units[k]
            if n not in u["orders"]:
                continue
            j = u["orders"].index(n)
            p = {"V": k[3], "u": u, "j": j, "s": s, "n": n, "S": float(u["S"][j]),
                 "bytes": float(u["comp_bytes"][j])}
            for field in ("ce_dev", "ce_test", "ce_seen", "ce_unseen") + CORR:
                p[field] = float(u[field][s, j])
            out.append(p)
        return out

    def words(self, corpus: str, rep: int) -> pd.DataFrame:
        """Test types in unit order, with train counts."""
        if (corpus, rep) not in self._words:
            test = pd.read_parquet(config.counts_path(self.mode, corpus, rep, "test"))
            train = pd.read_parquet(config.counts_path(self.mode, corpus, rep, "train"))
            tc = dict(zip(train["word"], train["count"]))
            test["train_count"] = np.array([tc.get(w, 0) for w in test["word"]], dtype=np.int64)
            self._words[(corpus, rep)] = test.rename(columns={"count": "test_count"})
        return self._words[(corpus, rep)]


def perword(p: dict) -> np.ndarray:
    return np.asarray(np.load(p["u"]["perword_path"], mmap_mode="r")[p["s"], p["j"]], dtype=np.float64)


def cell_perword(cell: dict) -> np.ndarray:
    return sum(w * perword(p) for p, w in cell["parts"] if w != 0.0)


def cell_docloss(cell: dict) -> np.ndarray:
    return sum(w * p["u"]["doc_loss"][p["s"], p["j"]] for p, w in cell["parts"] if w != 0.0)


def cell_label(cell: dict | None) -> str:
    if cell is None:
        return ""
    return "+".join(f"V{p['V']}:n{p['n']}:w{w:.3f}" for p, w in cell["parts"])


# ---------------------------------------------------------------------------
# Selection rules
# ---------------------------------------------------------------------------
def matched(st: Store, corpus: str, rep: int, tok: str, n: int, sm: str, target: float,
            variant: str = "main", key: str = "S") -> dict:
    """Interpolated cell of order n at size `target`: {parts, status, other}."""
    grid = st.grid(variant)
    pts = st.points(corpus, rep, tok, n, sm, variant)
    if key == "bytes":
        pts = [p for p in pts if p["bytes"] == p["bytes"]]
    found = crossings(pts, grid, target, key)
    if found:
        cells = [{"parts": [(lo, 1 - a), (hi, a)], "status": "ok", "other": ""} for lo, hi, a in found]
        cells.sort(key=lambda c: blend(c["parts"], "ce_dev"))
        cells[0]["other"] = "; ".join(f"{cell_label(c)} dev={blend(c['parts'], 'ce_dev'):.5f}" for c in cells[1:])
        return cells[0]
    by_v = {p["V"]: p[key] for p in pts}
    out_of_range = (grid[0] in by_v and by_v[grid[0]] > target) or (grid[-1] in by_v and by_v[grid[-1]] < target)
    complete = all(v in by_v for v in grid)
    status = "unattainable" if (out_of_range or complete) else ("missing_units" if pts else "no_units")
    return {"parts": [], "status": status, "other": ""}


def best(st: Store, corpus: str, rep: int, tok: str, sm: str, budget: float,
         variant: str = "main", key: str = "S") -> dict:
    """Lowest-dev-CE grid cell (V, n) with size <= budget; 'missing_units' if an absent unit could fit."""
    grid = st.grid(variant)
    cands: list[dict] = []
    incomplete = False
    for n in st.orders:
        pts = [p for p in st.points(corpus, rep, tok, n, sm, variant) if p["V"] in grid]
        cands += [p for p in pts if p[key] <= budget]  # nan size compares False
        have = {p["V"] for p in pts}
        for v in grid:
            # size grows with V: an absent V cannot fit if a smaller present V already exceeds the budget
            if v not in have and not any(p["V"] < v and not p[key] <= budget for p in pts):
                incomplete = True
    if not cands:
        return {"parts": [], "status": "missing_units" if incomplete else "unattainable", "other": ""}
    p = min(cands, key=lambda p: p["ce_dev"])
    return {"parts": [(p, 1.0)], "status": "missing_units" if incomplete else "ok", "other": ""}


def contrast_list(cfg: config.Config) -> list[dict]:
    out = [{"name": config.fixed_name(n, b), "kind": "fixed", "n": n, "B": b} for n, b in cfg.FIXED]
    out += [{"name": config.best_name(b), "kind": "best", "n": 0, "B": b} for b in cfg.BUDGETS]
    return out


def cell_for(st: Store, c: dict, corpus: str, rep: int, tok: str, sm: str, variant: str = "main") -> dict:
    if c["kind"] == "fixed":
        return matched(st, corpus, rep, tok, c["n"], sm, c["B"], variant)
    return best(st, corpus, rep, tok, sm, c["B"], variant)


def all_cells(st: Store, variant: str = "main", reps: Sequence[int] = config.REPS) -> dict[tuple, dict]:
    return {(corpus, rep, tok, sm, c["name"]): cell_for(st, c, corpus, rep, tok, sm, variant)
            for corpus in config.CORPORA for rep in reps for tok in TOKS for sm in SMOOTHERS
            for c in contrast_list(st.cfg)}


def rep_gaps(cells: dict, corpus: str, sm: str, name: str, field: str = "ce_test",
             reps: Sequence[int] = config.REPS) -> dict[int, float]:
    out = {}
    for rep in reps:
        b, u = cells[(corpus, rep, "bpe", sm, name)], cells[(corpus, rep, "unigram", sm, name)]
        if b["status"] == "ok" and u["status"] == "ok":
            out[rep] = blend(b["parts"], field) - blend(u["parts"], field)
    return out


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def write_csv(st: Store, name: str, rows: list[dict], columns: Sequence[str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(columns) if (columns and not rows) else None)
    df.to_csv(st.paths.RES / f"{name}.csv", index=False)
    logger.info(f"{name}.csv: {len(df)} rows")
    return df


def cells_table(st: Store) -> None:
    rows = []
    for key, u in sorted(st.units.items(), key=lambda kv: kv[0]):
        m = u["meta"]
        for j, n in enumerate(u["orders"]):
            for s, sm in enumerate(SMOOTHERS):
                row = {"corpus": m["corpus"], "replicate": m["rep"], "tokenizer": m["tok"],
                       "vocab_size_requested": m["V_requested"], "vocab_size_actual": m["V_actual"],
                       "ngram_order": n, "smoother": sm, "variant": m["variant"],
                       "ce_dev_bits_per_word": u["ce_dev"][s, j], "ce_test_bits_per_word": u["ce_test"][s, j],
                       "ce_test_seen_words_bits": u["ce_seen"][s, j],
                       "ce_test_unseen_words_bits": u["ce_unseen"][s, j],
                       "stored_ngrams_S": int(u["S"][j]), "stored_ngrams_S_plus_1": int(u["S_plus1"][j]),
                       "compressed_size_bytes": u["comp_bytes"][j]}
                for f in CORR:
                    row[f"{f.replace('pear', 'pearson').replace('spear', 'spearman')}_log2p_vs_log2count"] = u[f][s, j]
                kn = sm == "kn"
                row["discount_tuning_evaluations"] = int(u["nfev"][j]) if kn else None
                row["discount_tuning_converged"] = bool(u["converged"][j]) if kn else None
                row["discounts_at_bounds"] = int(u["n_at_bounds"][j]) if kn else None
                rows.append(row)
    write_csv(st, "cells", rows, ["corpus", "replicate", "tokenizer"])


def bootstrap_ci(st: Store, cells: dict, corpus: str, sm: str, name: str, reps: Sequence[int],
                 draws: dict) -> tuple[float, float]:
    """Paired bootstrap over test documents, gap averaged over replicates."""
    if not reps:
        return float("nan"), float("nan")
    total = np.zeros(N_BOOT)
    for rep in reps:
        b, u = cells[(corpus, rep, "bpe", sm, name)], cells[(corpus, rep, "unigram", sm, name)]
        doc_tokens = b["parts"][0][0]["u"]["doc_tokens"]
        if (corpus, rep) not in draws:
            rng = np.random.default_rng([0, config.CORPORA.index(corpus), rep])
            nd = len(doc_tokens)
            draws[(corpus, rep)] = rng.multinomial(nd, np.full(nd, 1.0 / nd), size=N_BOOT).astype(np.float64)
        W = draws[(corpus, rep)]
        total += (W @ (cell_docloss(b) - cell_docloss(u))) / (W @ doc_tokens)
    lo, hi = np.percentile(total / len(reps), [2.5, 97.5])
    return float(lo), float(hi)


def primary_table(st: Store, cells: dict) -> pd.DataFrame:
    rows, draws = [], {}
    contrasts = contrast_list(st.cfg)
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            group = []
            for c in contrasts:
                gaps = rep_gaps(cells, corpus, sm, c["name"])
                row: dict[str, Any] = {"corpus": corpus, "smoother": sm,
                                       "role": "primary" if sm == "kn" else "robustness",
                                       "contrast": c["name"], "budget_stored_ngrams": c["B"]}
                row.update(summarise(list(gaps.values())))
                row["bootstrap95_low"], row["bootstrap95_high"] = bootstrap_ci(
                    st, cells, corpus, sm, c["name"], list(gaps), draws)
                for rep in config.REPS:
                    row[f"gap_bits_rep{rep}"] = gaps.get(rep, float("nan"))
                    for tok in TOKS:
                        cell = cells[(corpus, rep, tok, sm, c["name"])]
                        row[f"status_{tok}_rep{rep}"] = cell["status"]
                        row[f"selected_{tok}_rep{rep}"] = cell_label(cell)
                        row[f"other_crossings_{tok}_rep{rep}"] = cell["other"]
                group.append(row)
            for row, p in zip(group, holm([r["t_test_p"] for r in group], len(contrasts))):
                complete = row["n_replicates"] == len(config.REPS)
                row["holm_p"] = p if complete else float("nan")
                row["verdict"] = verdict(row, row["holm_p"])
            rows += group
    head = ["corpus", "smoother", "role", "contrast", "budget_stored_ngrams", "n_replicates", "verdict",
            "mean_gap_bits", "sd_gap_bits", "ci95_low", "ci95_high", "ci90_low", "ci90_high",
            "bootstrap95_low", "bootstrap95_high", "n_replicates_with_sign_of_mean", "t_test_p", "holm_p"]
    df = pd.DataFrame(rows)
    df = df[head + [c for c in df.columns if c not in head]]
    df.to_csv(st.paths.RES / "primary_contrasts.csv", index=False)
    logger.info(f"primary_contrasts.csv: {len(df)} rows")
    return df


def interp_sensitivity(st: Store, primary: pd.DataFrame) -> pd.DataFrame:
    """Fixed contrasts with all main units versus the original V grid only (midpoint V dropped)."""
    orig = copy.copy(st)
    orig.units = {k: u for k, u in st.units.items()
                  if not (k[4] == "main" and k[2] != "char" and k[3] not in st.cfg.V_GRID)}
    cells = all_cells(orig)
    contrasts = contrast_list(st.cfg)
    rows = []
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            group = [summarise(list(rep_gaps(cells, corpus, sm, c["name"]).values())) for c in contrasts]
            adjusted = holm([g["t_test_p"] for g in group], len(contrasts))
            for c, b, p in zip(contrasts, group, adjusted):
                if c["kind"] != "fixed":
                    continue
                a = primary[(primary.corpus == corpus) & (primary.smoother == sm)
                            & (primary.contrast == c["name"])].iloc[0]
                row: dict[str, Any] = {"corpus": corpus, "smoother": sm, "contrast": c["name"]}
                full = b["n_replicates"] == len(config.REPS)
                for tag, d, v in (("all_units", a, a["verdict"]),
                                  ("original_grid", b, verdict(b, p if full else float("nan")))):
                    for k in ("n_replicates", "mean_gap_bits", "ci95_low", "ci95_high"):
                        row[f"{tag}_{k}"] = d[k]
                    row[f"{tag}_verdict"] = v
                row["mean_gap_difference_bits"] = row["all_units_mean_gap_bits"] - row["original_grid_mean_gap_bits"]
                rows.append(row)
    return write_csv(st, "interp_sensitivity", rows)


def fixed_yardstick(st: Store, cells: dict) -> pd.DataFrame:
    """Fixed-order contrasts set against the character model, over reps with both tokenizer cells ok."""
    rows = []
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            for con in contrast_list(st.cfg):
                if con["kind"] != "fixed":
                    continue
                reps = list(rep_gaps(cells, corpus, sm, con["name"]))
                ce = {t: _mean([blend(cells[(corpus, r, t, sm, con["name"])]["parts"], "ce_test") for r in reps])
                      for t in TOKS}
                ch = [char_choices(st, corpus, r, sm, con["B"]) for r in reps]
                gap = _mean(list(rep_gaps(cells, corpus, sm, con["name"]).values()))
                row = {"corpus": corpus, "smoother": sm, "contrast": con["name"], "budget_stored_ngrams": con["B"],
                       "n_replicates": len(reps), "ce_bpe": ce["bpe"], "ce_unigram": ce["unigram"],
                       "ce_char_largest_order_within_budget": _mean([c["ce_largest"] for c in ch]),
                       "ce_char_interpolated": _mean([c["ce_interp"] for c in ch]),
                       "mean_gap_bits": gap}
                for tag, col in (("largest", "ce_char_largest_order_within_budget"),
                                 ("interpolated", "ce_char_interpolated")):
                    den = row[col] - min(ce["bpe"], ce["unigram"])
                    row[f"gap_share_char_{tag}"] = abs(gap) / den if den != 0 else float("nan")
                rows.append(row)
    return write_csv(st, "fixed_yardstick", rows)


def dev_curve_end(st: Store) -> None:
    rows = []
    for corpus in config.CORPORA:
        for tok in TOKS:
            for sm in SMOOTHERS:
                for n in st.orders:
                    by_v: dict[int, list[float]] = {}
                    for rep in config.REPS:
                        for p in st.points(corpus, rep, tok, n, sm, "main"):
                            if p["V"] in st.cfg.V_GRID:
                                by_v.setdefault(p["V"], []).append(p["ce_dev"])
                    if not by_v:
                        continue
                    most = max(len(x) for x in by_v.values())
                    curve = {v: float(np.mean(x)) for v, x in sorted(by_v.items()) if len(x) == most}
                    vs = list(curve)
                    v_min = min(curve, key=curve.get)
                    rows.append({"corpus": corpus, "tokenizer": tok, "smoother": sm, "ngram_order": n,
                                 "largest_V_present": vs[-1], "grid_complete": len(vs) == len(st.cfg.V_GRID),
                                 "n_replicates": most, "V_at_min_mean_dev_ce": v_min,
                                 "mean_dev_ce_at_min": curve[v_min], "mean_dev_ce_at_largest_V": curve[vs[-1]],
                                 "shape": "turned upward" if v_min != vs[-1] else "still falling at largest V"})
    write_csv(st, "dev_curve_end", rows, ["corpus", "tokenizer", "smoother", "ngram_order", "shape"])


def equal_v_gaps(st: Store) -> dict[tuple, dict]:
    """(corpus, smoother, n, V) -> gap summary over replicates with both tokenizers."""
    out = {}
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            for n in st.orders:
                pts = {(rep, tok): {p["V"]: p for p in st.points(corpus, rep, tok, n, sm, "main")}
                       for rep in config.REPS for tok in TOKS}
                for V in sorted({v for d in pts.values() for v in d}):
                    both = [r for r in config.REPS if V in pts[(r, "bpe")] and V in pts[(r, "unigram")]]
                    if not both:
                        continue
                    g = [pts[(r, "bpe")][V]["ce_test"] - pts[(r, "unigram")][V]["ce_test"] for r in both]
                    info = summarise(g)
                    info["S_mean"] = {t: float(np.mean([pts[(r, t)][V]["S"] for r in both])) for t in TOKS}
                    out[(corpus, sm, n, V)] = info
    return out


def matched_gap(st: Store, corpus: str, sm: str, n: int, B: float) -> tuple[list[float], int]:
    gaps, missing = [], 0
    for rep in config.REPS:
        b, u = (matched(st, corpus, rep, t, n, sm, B) for t in TOKS)
        if b["status"] == "ok" and u["status"] == "ok":
            gaps.append(blend(b["parts"], "ce_test") - blend(u["parts"], "ce_test"))
        elif "missing_units" in (b["status"], u["status"]) or "no_units" in (b["status"], u["status"]):
            missing += 1
    return gaps, missing


def equal_v_and_matched(st: Store) -> tuple[pd.DataFrame, pd.DataFrame]:
    eq = equal_v_gaps(st)
    eq_df = write_csv(st, "equal_V_gap", [
        {"corpus": c, "smoother": sm, "ngram_order": n, "vocab_size": V, "n_replicates": i["n_replicates"],
         "mean_gap_bits": i["mean_gap_bits"], "sd_gap_bits": i["sd_gap_bits"],
         "mean_S_bpe": i["S_mean"]["bpe"], "mean_S_unigram": i["S_mean"]["unigram"]}
        for (c, sm, n, V), i in eq.items()], ["corpus", "smoother", "ngram_order", "vocab_size", "mean_gap_bits"])

    lo, hi = (1e3, 1e6) if st.mode == "full" else (300, 5e4)
    rows = []
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            for n in st.orders:
                for B in np.geomspace(lo, hi, 25):
                    gaps, missing = matched_gap(st, corpus, sm, n, float(B))
                    s = summarise(gaps)
                    rows.append({"corpus": corpus, "smoother": sm, "ngram_order": n,
                                 "budget_stored_ngrams": float(B), "n_replicates_attainable": len(gaps),
                                 "n_replicates_missing_units": missing, "mean_gap_bits": s["mean_gap_bits"],
                                 "sd_gap_bits": s["sd_gap_bits"]})
    curve = write_csv(st, "matched_curve", rows)

    flips = []
    for (corpus, sm, n, V), i in eq.items():
        B = math.sqrt(i["S_mean"]["bpe"] * i["S_mean"]["unigram"])
        gaps, _ = matched_gap(st, corpus, sm, n, B)
        if gaps and np.sign(np.mean(gaps)) != np.sign(i["mean_gap_bits"]):
            flips.append({"corpus": corpus, "smoother": sm, "ngram_order": n, "vocab_size": V,
                          "equal_V_mean_gap_bits": i["mean_gap_bits"],
                          "equal_V_n_replicates": i["n_replicates"], "matched_budget_stored_ngrams": B,
                          "matched_mean_gap_bits": float(np.mean(gaps)), "matched_n_replicates": len(gaps)})
    write_csv(st, "sign_flips", flips, ["corpus", "smoother", "ngram_order", "vocab_size", "equal_V_mean_gap_bits",
                                        "equal_V_n_replicates", "matched_budget_stored_ngrams",
                                        "matched_mean_gap_bits", "matched_n_replicates"])
    return eq_df, curve


def compressed_contrasts(st: Store) -> pd.DataFrame:
    budgets = dict(zip(st.cfg.BUDGETS, [n for n, _ in st.cfg.FIXED]))  # order 2, 2, 3
    rows = []
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            star: dict[int, tuple[float, int]] = {}
            for B, n in budgets.items():
                logs = []
                for rep in config.REPS:
                    for tok in TOKS:
                        c = matched(st, corpus, rep, tok, n, sm, B)
                        if c["status"] == "ok" and all(p["bytes"] == p["bytes"] for p, _ in c["parts"]):
                            logs.append(math.log(blend(c["parts"], "bytes")))
                star[B] = (float(math.exp(np.mean(logs))) if logs else float("nan"), len(logs))
            for con in contrast_list(st.cfg):
                size, n_used = star[con["B"]]
                cells = {}
                for rep in config.REPS:
                    for tok in TOKS:
                        if size != size:
                            cell = {"parts": [], "status": "no_units", "other": ""}
                        elif con["kind"] == "fixed":
                            cell = matched(st, corpus, rep, tok, con["n"], sm, size, key="bytes")
                        else:
                            cell = best(st, corpus, rep, tok, sm, size, key="bytes")
                        cells[(corpus, rep, tok, sm, con["name"])] = cell
                gaps = rep_gaps(cells, corpus, sm, con["name"])
                s = summarise(list(gaps.values()))
                row = {"corpus": corpus, "smoother": sm, "contrast": con["name"],
                       "stored_ngram_budget_B": con["B"], "compressed_budget_bytes": size,
                       "n_values_in_compressed_budget": n_used, "n_values_expected": 2 * len(config.REPS),
                       "complete": n_used == 2 * len(config.REPS) and len(gaps) == len(config.REPS)}
                row.update({k: s[k] for k in ("n_replicates", "mean_gap_bits", "sd_gap_bits", "ci95_low",
                                              "ci95_high", "t_test_p")})
                for rep in config.REPS:
                    row[f"gap_bits_rep{rep}"] = gaps.get(rep, float("nan"))
                    for tok in TOKS:
                        cell = cells[(corpus, rep, tok, sm, con["name"])]
                        row[f"status_{tok}_rep{rep}"] = cell["status"]
                        row[f"selected_{tok}_rep{rep}"] = cell_label(cell)
                rows.append(row)
    return write_csv(st, "compressed_contrasts", rows)


def decomposition(st: Store, cells: dict) -> float:
    """Split each replicate gap by word group; returns the max additivity error."""
    rows, max_err = [], 0.0
    for (corpus, rep, tok, sm, name), b in cells.items():
        if tok != "bpe":
            continue
        u = cells[(corpus, rep, "unigram", sm, name)]
        if b["status"] != "ok" or u["status"] != "ok":
            continue
        con = next(c for c in contrast_list(st.cfg) if c["name"] == name)
        w = st.words(corpus, rep)
        f = w["test_count"].to_numpy(float) / w["test_count"].sum()
        seen = w["train_count"].to_numpy() > 0
        covered = seen.copy()
        cover_v = {}
        for t, cell in (("bpe", b), ("unigram", u)):
            if con["kind"] == "fixed":
                pts = [p for p in st.points(corpus, rep, t, con["n"], sm, "main") if p["V"] in st.cfg.V_GRID]
                pts = pts or [p for p, _ in cell["parts"]]
                p = min(pts, key=lambda p: abs(math.log(p["S"]) - math.log(con["B"])))
            else:
                p = cell["parts"][0][0]
            cover_v[t] = (p["V"], p["n"])
            covered &= p["u"]["pieces_per_test_word"] <= p["n"] - 1
        diff = f * (cell_perword(u) - cell_perword(b))  # loss_bpe - loss_uni
        parts = {"seen_covered_both": diff[covered].sum(), "seen_other": diff[seen & ~covered].sum(),
                 "unseen": diff[~seen].sum()}
        gap = float(np.sum(diff))
        err = abs(sum(parts.values()) - gap)
        max_err = max(max_err, float(err))
        row = {"corpus": corpus, "replicate": rep, "smoother": sm, "contrast": name, "gap_bits": gap,
               "gap_from_unit_ce_bits": blend(b["parts"], "ce_test") - blend(u["parts"], "ce_test")}
        for k, v in parts.items():
            row[f"part_{k}_bits"] = float(v)
        row.update({"token_share_seen_covered_both": float(f[covered].sum()),
                    "token_share_seen_other": float(f[seen & ~covered].sum()),
                    "token_share_unseen": float(f[~seen].sum()),
                    "coverage_model_bpe": f"V{cover_v['bpe'][0]}:n{cover_v['bpe'][1]}",
                    "coverage_model_unigram": f"V{cover_v['unigram'][0]}:n{cover_v['unigram'][1]}"})
        rows.append(row)
    write_csv(st, "decomposition", rows, ["corpus", "replicate", "smoother", "contrast", "gap_bits"])
    return max_err


def char_choices(st: Store, corpus: str, rep: int, sm: str, B: float) -> dict:
    """Character-model yardsticks of one replicate: largest order with S<=B, interpolated, dev-best."""
    u = st.unit(corpus, rep, "char", 27)
    out = {"ce_largest": float("nan"), "largest": None, "ce_interp": float("nan"), "best_dev": None}
    if u is None:
        return out
    s = SMOOTHERS.index(sm)
    pts = [{"V": n, "S": float(u["S"][j]), "ce_test": float(u["ce_test"][s, j]),
            "ce_dev": float(u["ce_dev"][s, j]), "ce_unseen": float(u["ce_unseen"][s, j]),
            "u": u, "j": j, "s": s, "n": n} for j, n in enumerate(u["orders"])]
    fit = [p for p in pts if p["S"] <= B]
    if fit:
        out["largest"] = max(fit, key=lambda p: p["n"])
        out["ce_largest"] = out["largest"]["ce_test"]
        out["best_dev"] = min(fit, key=lambda p: p["ce_dev"])
    found = crossings(pts, [p["n"] for p in pts], B)
    if found:
        lo, hi, a = found[0]
        out["ce_interp"] = blend([(lo, 1 - a), (hi, a)], "ce_test")
    return out


# ---------------------------------------------------------------------------
# Lookup-table baseline
# ---------------------------------------------------------------------------
def lookup_models(st: Store) -> dict[tuple, dict]:
    """(corpus, rep, B) -> {ce_test, size, K, S3, log2p (test types)}; cached on disk."""
    import ngram
    import tok

    cache_path = st.paths.RES / "lookup_cache.json"
    cache = config.read_json(cache_path, default={}) or {}
    store_dir = st.paths.PERWORD.parent / "lookup"
    store_dir.mkdir(parents=True, exist_ok=True)
    out: dict[tuple, dict] = {}
    for corpus in config.CORPORA:
        for rep in config.REPS:
            files = [config.counts_path(st.mode, corpus, rep, s) for s in ("train", "test")]
            if not all(f.exists() for f in files):
                continue
            sha = "".join(config.sha256_file(f)[:16] for f in files)
            todo = []
            for B in st.cfg.BUDGETS:
                key, npy = f"{corpus}_r{rep}_B{B}", store_dir / f"{corpus}_r{rep}_B{B}.npy"
                if cache.get(key, {}).get("data_sha") == sha and npy.exists():
                    out[(corpus, rep, B)] = {**cache[key], "log2p": np.load(npy)}
                else:
                    todo.append(B)
            if not todo:
                continue
            train = pd.read_parquet(files[0])
            test = pd.read_parquet(files[1])
            tr = dict(zip(train["word"], train["count"].astype(int)))
            universe = sorted(set(tr).union(test["word"]))
            index = {w: i for i, w in enumerate(universe)}
            counts = np.array([tr.get(w, 0) for w in universe], dtype=np.int64)
            model = ngram.NGram(tok.char_tokenizer().encode(universe), 27, counts, 3)
            lp_char = model.wb_logprobs([3])[3]
            S3 = model.S(3)
            p_char = np.exp2(lp_char)
            N = int(counts.sum())
            ranked = sorted(tr.items(), key=lambda kv: (-kv[1], kv[0]))
            test_idx = np.array([index[w] for w in test["word"]], dtype=np.int64)
            test_counts = test["count"].to_numpy(float)
            for B in todo:
                K = max(0, min(B - S3, len(ranked)))
                in_table = np.zeros(len(universe), dtype=bool)
                in_table[[index[w] for w, _ in ranked[:K]]] = True
                table_mass = counts[in_table].sum() / (N + K)
                escape = 1.0 - table_mass
                with np.errstate(divide="ignore", invalid="ignore"):
                    lp = math.log2(escape) + lp_char - math.log2(1.0 - p_char[in_table].sum())
                    lp[in_table] = np.log2(counts[in_table] / (N + K))
                lp = lp[test_idx]
                info = {"data_sha": sha, "K": int(K), "S3": int(S3), "size": int(K + S3),
                        "ce_test": float(-np.dot(test_counts, lp) / test_counts.sum())}
                key = f"{corpus}_r{rep}_B{B}"
                np.save(store_dir / f"{key}.npy", lp)
                cache[key] = info
                out[(corpus, rep, B)] = {**info, "log2p": lp}
            config.atomic_write_json(cache_path, cache)
            logger.info(f"lookup baseline computed for {corpus} r{rep}")
    return out


def yardstick(st: Store, cells: dict, lookup: dict) -> pd.DataFrame:
    rows = []
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            for B in st.cfg.BUDGETS:
                for rep in config.REPS:
                    ch = char_choices(st, corpus, rep, sm, B)
                    bc = [cells[(corpus, rep, t, sm, config.best_name(B))] for t in TOKS]
                    ce = [blend(c["parts"], "ce_test") if c["status"] == "ok" else float("nan") for c in bc]
                    lk = lookup.get((corpus, rep, B))
                    rows.append({"corpus": corpus, "smoother": sm, "budget_stored_ngrams": B, "replicate": rep,
                                 "ce_char_largest_order_within_budget": ch["ce_largest"],
                                 "char_largest_order": ch["largest"]["n"] if ch["largest"] else float("nan"),
                                 "ce_char_interpolated": ch["ce_interp"], "ce_bpe_best": ce[0],
                                 "ce_unigram_best": ce[1],
                                 "ce_lookup_table_witten_bell_chars": lk["ce_test"] if lk else float("nan"),
                                 "lookup_table_actual_size": lk["size"] if lk else float("nan")})
    per_rep = pd.DataFrame(rows)

    def derive(d: pd.DataFrame) -> pd.DataFrame:
        d["bpe_minus_char_largest_bits"] = d["ce_bpe_best"] - d["ce_char_largest_order_within_budget"]
        d["unigram_minus_char_largest_bits"] = d["ce_unigram_best"] - d["ce_char_largest_order_within_budget"]
        d["bpe_minus_unigram_bits"] = d["ce_bpe_best"] - d["ce_unigram_best"]
        low = np.minimum(d["ce_bpe_best"], d["ce_unigram_best"])
        for tag, col in (("largest", "ce_char_largest_order_within_budget"), ("interpolated", "ce_char_interpolated")):
            den = d[col] - low
            d[f"tokenizer_gap_as_fraction_of_gain_over_char_{tag}"] = (
                d["bpe_minus_unigram_bits"].abs() / den.where(den != 0))
        return d

    per_rep = derive(per_rep)
    per_rep.to_csv(st.paths.RES / "yardstick_per_replicate.csv", index=False)
    keys = ["corpus", "smoother", "budget_stored_ngrams"]
    base = [c for c in per_rep.columns if c.startswith(("ce_", "char_", "lookup_"))]
    mean_rows = []
    for key, g in per_rep.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        for c in base:
            row[c] = _mean(g[c])
        row["n_replicates_with_bpe_and_unigram"] = int((g["ce_bpe_best"].notna() & g["ce_unigram_best"].notna()).sum())
        row["n_replicates_with_char"] = int(g["ce_char_largest_order_within_budget"].notna().sum())
        mean_rows.append(row)
    mean = derive(pd.DataFrame(mean_rows))
    mean.to_csv(st.paths.RES / "yardstick.csv", index=False)
    logger.info(f"yardstick.csv: {len(mean)} rows")
    return mean


def unseen_table(st: Store, cells: dict) -> None:
    rows = []
    uniform: dict[tuple, float] = {}
    for corpus in config.CORPORA:
        for rep in config.REPS:
            f = config.counts_path(st.mode, corpus, rep, "train")
            if not f.exists():
                continue
            w = st.words(corpus, rep)
            train = pd.read_parquet(f)
            hist = np.bincount(train["word"].str.len(), weights=train["count"], minlength=31)[1:31] + 0.5
            p_len = hist / hist.sum()
            un = w[w["train_count"] == 0]
            if len(un):
                L = un["word"].str.len().to_numpy()
                lp = np.log2(p_len[L - 1]) - L * math.log2(26)
                uniform[(corpus, rep)] = float(-np.dot(un["test_count"], lp) / un["test_count"].sum())
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            for con in contrast_list(st.cfg):
                group = []
                for rep in config.REPS:
                    bc = [cells[(corpus, rep, t, sm, con["name"])] for t in TOKS]
                    ch = char_choices(st, corpus, rep, sm, con["B"])["best_dev"]
                    ce = [blend(c["parts"], "ce_unseen") if c["status"] == "ok" else float("nan") for c in bc]
                    w = st.words(corpus, rep) if (corpus, rep) in uniform else None
                    group.append({"corpus": corpus, "smoother": sm, "contrast": con["name"], "replicate": rep,
                                  "unseen_test_tokens": int(w.loc[w["train_count"] == 0, "test_count"].sum())
                                  if w is not None else float("nan"),
                                  "ce_per_unseen_token_bpe": ce[0], "ce_per_unseen_token_unigram": ce[1],
                                  "ce_per_unseen_token_uniform_letters": uniform.get((corpus, rep), float("nan")),
                                  "ce_per_unseen_token_best_char_model": ch["ce_unseen"] if ch else float("nan"),
                                  "best_char_model_order": ch["n"] if ch else float("nan")})
                mean = {k: group[0][k] for k in ("corpus", "smoother", "contrast")}
                mean["replicate"] = "mean"
                for k in list(group[0])[4:]:
                    mean[k] = _mean([g[k] for g in group])
                rows += group + [mean]
    write_csv(st, "unseen", rows)


def correlations(st: Store, cells: dict) -> None:
    from scipy.stats import rankdata

    names = {"pear_seen": "pearson_seen", "pear_unseen": "pearson_unseen",
             "spear_seen": "spearman_seen", "spear_unseen": "spearman_unseen"}
    rows = []
    for (corpus, rep, tok, sm, name), cell in cells.items():
        if cell["status"] != "ok":
            continue
        w = st.words(corpus, rep)
        lp = cell_perword(cell)
        freq = w["test_count"].to_numpy() >= 5
        seen = w["train_count"].to_numpy() > 0
        log_c = np.log2(w["test_count"].to_numpy(float))
        row = {"corpus": corpus, "replicate": rep, "smoother": sm, "contrast": name, "tokenizer": tok,
               "ce_test_bits_per_word": blend(cell["parts"], "ce_test")}
        for g, mask in (("seen", seen & freq), ("unseen", ~seen & freq)):
            x, y = lp[mask], log_c[mask]
            ok = len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0
            row[f"pearson_{g}"] = float(np.corrcoef(x, y)[0, 1]) if ok else float("nan")
            row[f"spearman_{g}"] = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]) if ok else float("nan")
            row[f"n_types_{g}"] = int(mask.sum())
        rows.append(row)
    df = write_csv(st, "correlations", rows, ["corpus", "replicate", "smoother", "contrast", "tokenizer"])

    out: list[dict] = []

    def check(corpus: str, sm: str, cell: str, gap: float, diffs: dict[str, float], n_reps: int) -> None:
        for metric, d in diffs.items():
            if (d > 0.01 and gap > 0) or (d < -0.01 and gap < 0):
                out.append({"corpus": corpus, "smoother": sm, "cell": cell, "correlation": metric,
                            "correlation_bpe_minus_unigram": d, "ce_gap_bpe_minus_unigram_bits": gap,
                            "correlation_favours": "BPE" if d > 0 else "unigram",
                            "cross_entropy_favours": "unigram" if gap > 0 else "BPE", "n_replicates": n_reps})

    if len(df):
        for (corpus, sm, name), g in df.groupby(["corpus", "smoother", "contrast"]):
            piv = g.pivot(index="replicate", columns="tokenizer",
                          values=list(names.values()) + ["ce_test_bits_per_word"]).dropna(how="all")
            if not {("ce_test_bits_per_word", t) for t in TOKS} <= set(piv.columns):
                continue
            piv = piv[piv[("ce_test_bits_per_word", "bpe")].notna() & piv[("ce_test_bits_per_word", "unigram")].notna()]
            if len(piv):
                d = {m: float((piv[(m, "bpe")] - piv[(m, "unigram")]).mean()) for m in names.values()}
                gap = float((piv[("ce_test_bits_per_word", "bpe")] - piv[("ce_test_bits_per_word", "unigram")]).mean())
                check(corpus, sm, name, gap, d, len(piv))
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            for n in st.orders:
                pts = {(r, t): {p["V"]: p for p in st.points(corpus, r, t, n, sm, "main")}
                       for r in config.REPS for t in TOKS}
                for V in st.cfg.V_GRID:
                    both = [r for r in config.REPS if V in pts[(r, "bpe")] and V in pts[(r, "unigram")]]
                    if not both:
                        continue
                    mean_diff = lambda f: _mean([pts[(r, "bpe")][V][f] - pts[(r, "unigram")][V][f]  # noqa: E731
                                                 for r in both])
                    check(corpus, sm, f"grid_n{n}_V{V}", mean_diff("ce_test"),
                          {names[f]: mean_diff(f) for f in CORR}, len(both))
    write_csv(st, "correlation_disagreements", out,
              ["corpus", "smoother", "cell", "correlation", "correlation_bpe_minus_unigram",
               "ce_gap_bpe_minus_unigram_bits", "correlation_favours", "cross_entropy_favours", "n_replicates"])


def training_size(st: Store, cells: dict) -> pd.DataFrame:
    small = all_cells(st, "ts500k")
    rows = []
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            for con in contrast_list(st.cfg):
                g_small = rep_gaps(small, corpus, sm, con["name"])
                g_full = rep_gaps(cells, corpus, sm, con["name"])
                s, f = summarise(list(g_small.values())), summarise(list(g_full.values()))
                row = {"corpus": corpus, "smoother": sm, "contrast": con["name"],
                       "small_training_words": st.cfg.TRAIN500K_WORDS, "large_training_words": st.cfg.TRAIN_WORDS}
                for tag, d in (("small_training", s), ("large_training", f)):
                    for k in ("n_replicates", "mean_gap_bits", "sd_gap_bits", "ci95_low", "ci95_high"):
                        row[f"{tag}_{k}"] = d[k]
                row["complete"] = s["n_replicates"] == len(config.REPS)
                for rep in config.REPS:
                    row[f"small_training_gap_bits_rep{rep}"] = g_small.get(rep, float("nan"))
                    for tok in TOKS:
                        cell = small[(corpus, rep, tok, sm, con["name"])]
                        row[f"small_training_status_{tok}_rep{rep}"] = cell["status"]
                        row[f"small_training_selected_{tok}_rep{rep}"] = cell_label(cell)
                rows.append(row)
    return write_csv(st, "training_size", rows)


def dsep_table(st: Store, cells: dict) -> pd.DataFrame:
    sep = all_cells(st, "dsep", reps=(0,))
    rows = []
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            for con in contrast_list(st.cfg):
                a = rep_gaps(sep, corpus, sm, con["name"], reps=(0,)).get(0, float("nan"))
                b = rep_gaps(cells, corpus, sm, con["name"], reps=(0,)).get(0, float("nan"))
                row = {"corpus": corpus, "replicate": 0, "smoother": sm, "contrast": con["name"],
                       "gap_bits_dollar_separate": a, "gap_bits_main": b, "dollar_separate_minus_main_bits": a - b}
                for tok in TOKS:
                    cell = sep[(corpus, 0, tok, sm, con["name"])]
                    row[f"status_dollar_separate_{tok}"] = cell["status"]
                    row[f"selected_dollar_separate_{tok}"] = cell_label(cell)
                for tag, src in (("dollar_separate", sep), ("main", cells)):
                    for tok in TOKS:
                        cell = src[(corpus, 0, tok, sm, con["name"])]
                        row[f"ce_test_{tok}_{tag}"] = (blend(cell["parts"], "ce_test") if cell["status"] == "ok"
                                                       else float("nan"))
                rows.append(row)
    return write_csv(st, "dsep", rows)


def predictions_check(st: Store, primary: pd.DataFrame, eq: pd.DataFrame) -> pd.DataFrame:
    cfg = st.cfg
    rows: list[dict] = []

    def add(pid: str, what: str, corpus: str, sm: str, rec: dict | None, lo: float, hi: float) -> None:
        m = rec["mean_gap_bits"] if rec else float("nan")
        have = m == m
        sign = None
        if have:
            sign = bool(m > 0) if lo > 0 or (lo >= 0 and hi > 0) else bool(m < 0)
        rows.append({"prediction": pid, "quantity": what, "corpus": corpus, "smoother": sm,
                     "n_replicates": rec["n_replicates"] if rec else 0, "observed_mean_gap_bits": m,
                     "ci95_low": rec.get("ci95_low", float("nan")) if rec else float("nan"),
                     "ci95_high": rec.get("ci95_high", float("nan")) if rec else float("nan"),
                     "predicted_low": lo, "predicted_high": hi, "sign_as_predicted": sign,
                     "inside_predicted_range": bool(lo <= m <= hi) if have else None})

    def equal(corpus: str, sm: str, n: int, V: int) -> dict | None:
        if not len(eq):
            return None
        r = eq[(eq.corpus == corpus) & (eq.smoother == sm) & (eq.ngram_order == n) & (eq.vocab_size == V)]
        if not len(r):
            return None
        d = r.iloc[0].to_dict()
        k = int(d["n_replicates"])
        h = float(stats.t.ppf(0.975, k - 1)) * d["sd_gap_bits"] / math.sqrt(k) if k >= 2 else float("nan")
        d["ci95_low"], d["ci95_high"] = d["mean_gap_bits"] - h, d["mean_gap_bits"] + h
        return d

    inf = float("inf")
    for corpus in config.CORPORA:
        for sm in SMOOTHERS:
            for pid, (n, B), lo, hi in (("i", cfg.FIXED[1], 0.08, 0.14), ("ii", cfg.FIXED[0], -0.07, -0.01),
                                        ("iii", cfg.FIXED[2], -0.04, -0.02)):
                r = primary[(primary.corpus == corpus) & (primary.smoother == sm)
                            & (primary.contrast == config.fixed_name(n, B))].iloc[0].to_dict()
                add(pid, f"matched-size gap order {n} at {B} stored n-grams", corpus, sm, r, lo, hi)
            add("iv", f"equal-V gap order 2 at V={cfg.REF_V}", corpus, sm, equal(corpus, sm, 2, cfg.REF_V),
                -0.12, -0.08)
            for V in (v for v in (220, 330, 500, 750, 1000) if v in cfg.V_GRID):
                add("v", f"equal-V gap order 1 at V={V}", corpus, sm, equal(corpus, sm, 1, V), 0.3, 0.6)
            for n in (2, 3, 4):
                add("vi", f"equal-V gap order {n} at V=100 (predicted > 0)", corpus, sm,
                    equal(corpus, sm, n, 100), 0.0, inf)
    return write_csv(st, "predictions_check", rows)


def pilot_sanity(st: Store) -> None:
    if st.mode != "full":
        return
    pilot = {"bpe": {1: 17.6, 2: 13.5, 3: 11.7}, "unigram": {1: 17.0, 2: 13.6, 3: 11.8}}
    pilot_s = {("bpe", 1000): 53000, ("unigram", 1000): 48000, ("bpe", 330): 21000, ("unigram", 330): 21000}
    rows, devs, s_notes = [], [], []
    for tok in TOKS:
        for V in (1000, 330):
            u = st.unit("wikitext", 0, tok, V)
            if u is None:
                continue
            for n in (1, 2, 3) if V == 1000 else (2,):
                if n not in u["orders"]:
                    continue
                j = u["orders"].index(n)
                ce = float(u["ce_test"][1, j])
                ref = pilot[tok][n] if V == 1000 else float("nan")
                ref_s = pilot_s[(tok, V)] if n == 2 else float("nan")
                if V == 1000:
                    devs.append(abs(ce - ref))
                if n == 2:
                    s_notes.append(f"{tok} V={V} order-2 S={int(u['S'][j])} (pilot about {ref_s})")
                rows.append({"tokenizer": tok, "vocab_size": V, "ngram_order": n, "ce_test_witten_bell_bits": ce,
                             "pilot_ce_bits": ref, "difference_bits": ce - ref,
                             "stored_ngrams_S": int(u["S"][j]), "pilot_stored_ngrams_S_approx": ref_s})
    write_csv(st, "pilot_sanity", rows, ["tokenizer", "vocab_size", "ngram_order"])
    value = max(devs) if devs else None
    config.add_check(st.mode, "pilot_sanity", value, 0.5, len(devs) == 6 and value <= 0.5,
                     f"max |WB test CE - pilot| bits, wikitext r0 V=1000 orders 1-3 ({len(devs)}/6 cells); "
                     + "; ".join(s_notes))


def kn_wb_inspection(st: Store) -> None:
    """Rebuild the models of the cells where tuned KN is worst relative to WB on dev."""
    import run_units

    worst: dict[tuple, tuple[float, int]] = {}
    for key, u in st.units.items():
        if key[4] == "interp" and st.unit(*key[:4]) is not None:
            continue  # same model as the main unit
        for j, n in enumerate(u["orders"]):
            d = float(u["ce_dev"][0, j] - u["ce_dev"][1, j])
            if key not in worst or d > worst[key][0]:
                worst[key] = (d, j)
    out_path = st.paths.RES / "kn_wb_inspection.csv"
    cols = ["unit", "ngram_order", "kn_tuned_dev_ce_bits", "wb_dev_ce_bits", "kn_minus_wb_bits",
            "kn_with_raw_lower_order_counts_dev_ce_bits", "tuned_discounts_json", "rebuild_note"]
    picked = sorted(worst.items(), key=lambda kv: (-kv[1][0], kv[0]))[:5]
    signature = [[st.units[k]["path"].stem, st.units[k]["meta"]["settings_hash"], j] for k, (_, j) in picked]
    sig_path = st.paths.RES / "kn_wb_inspection_cache.json"
    if out_path.exists() and config.read_json(sig_path) == signature:
        return
    rows = []
    for key, (_, j) in picked:
        u = st.units[key]
        m, n = u["meta"], u["orders"][j]
        with np.load(u["path"], allow_pickle=False) as z:
            D = z["discounts"][j, :n]
        unit = run_units.Unit(m["corpus"], m["rep"], m["tok"], m["V_requested"], m["variant"], tuple(u["orders"]))
        row = {"unit": u["path"].stem, "ngram_order": n, "kn_tuned_dev_ce_bits": float(u["ce_dev"][0, j]),
               "wb_dev_ce_bits": float(u["ce_dev"][1, j]),
               "kn_minus_wb_bits": float(u["ce_dev"][0, j] - u["ce_dev"][1, j]),
               "tuned_discounts_json": json.dumps(D.tolist())}
        try:
            b = run_units.build_model(st.mode, unit, st.paths.SPMDIR / "inspection")
            model, dev = b["model"], b["dev"]
            rebuilt = model.dev_ce_and_grad(n, D, dev)[0]
            for k in range(1, n):
                model.cont[k] = model.raw[k].copy()
            model._cache.clear()
            row["kn_with_raw_lower_order_counts_dev_ce_bits"] = model.dev_ce_and_grad(n, D, dev)[0]
            row["rebuild_note"] = f"rebuilt tuned dev CE differs from stored by {rebuilt - row['kn_tuned_dev_ce_bits']:.1e}"
        except Exception as e:
            logger.warning(f"inspection rebuild failed for {row['unit']}: {e!r}")
            row["rebuild_note"] = f"rebuild failed: {e!r}"
        rows.append(row)
    write_csv(st, "kn_wb_inspection", rows, cols)
    config.atomic_write_json(sig_path, signature)


# ---------------------------------------------------------------------------
# Per-word tables and method_out.json
# ---------------------------------------------------------------------------
def per_word_tables(st: Store, cells: dict, lookup: dict) -> None:
    out_dir = st.paths.RES / "per_word"
    out_dir.mkdir(parents=True, exist_ok=True)
    for corpus in config.CORPORA:
        for rep in config.REPS:
            used = [(k, c) for k, c in cells.items() if k[:2] == (corpus, rep) and c["status"] == "ok"]
            chars = [(B, char_choices(st, corpus, rep, "kn", B)) for B in st.cfg.BUDGETS]
            if not used and not any(c["largest"] for _, c in chars):
                continue
            w = st.words(corpus, rep)
            cols: dict[str, Any] = {k: w[k].to_numpy() for k in ("word", "train_count", "test_count")}
            segs: dict[str, dict] = {}
            for (_, _, tok, sm, _), cell in used:
                for p, _w in cell["parts"]:
                    name = f"log2p_{tok}_n{p['n']}_V{p['V']}" + ("_wb" if sm == "wb" else "")
                    if name not in cols:
                        cols[name] = perword(p).astype(np.float32)
                    segs[f"seg_{tok}_V{p['V']}"] = p["u"]
            for name, u in segs.items():
                with np.load(u["path"], allow_pickle=False) as z:
                    cols[name] = str(z["seg"]).split("\n")
            for B, ch in chars:
                for p in (ch["largest"], ch["best_dev"]):
                    if p:
                        cols.setdefault(f"log2p_char_n{p['n']}", perword(p).astype(np.float32))
                if (corpus, rep, B) in lookup:
                    cols[f"log2p_lookup_B{B}"] = lookup[(corpus, rep, B)]["log2p"].astype(np.float32)
            pd.DataFrame(cols).to_parquet(out_dir / f"{corpus}_r{rep}.parquet", index=False)


def method_out(st: Store, cells: dict, lookup: dict, primary: pd.DataFrame, yard: pd.DataFrame,
               preds: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> Path:
    cfg = st.cfg
    datasets = []
    for corpus, label in (("wikitext", "wikitext103_rep0_test_words"), ("gutenberg", "gutenberg_rep0_test_words")):
        if not config.counts_path(st.mode, corpus, 0, "test").exists():
            continue
        w = st.words(corpus, 0)
        columns: dict[str, np.ndarray] = {}
        for con in contrast_list(cfg):
            for tok in TOKS:
                cell = cells[(corpus, 0, tok, "kn", con["name"])]
                if cell["status"] == "ok":
                    key = f"n{con['n']}_B{con['B']}" if con["kind"] == "fixed" else f"best_B{con['B']}"
                    columns[f"predict_{tok}_{key}"] = cell_perword(cell)
        for B in cfg.BUDGETS:
            ch = char_choices(st, corpus, 0, "kn", B)["largest"]
            if ch:
                columns[f"predict_char_B{B}"] = perword(ch)
            if (corpus, 0, B) in lookup:
                columns[f"predict_lookup_table_B{B}"] = lookup[(corpus, 0, B)]["log2p"]
        text = {k: [f"{x:.4f}" for x in v.tolist()] for k, v in columns.items()}
        examples = []
        for i, (word, tr, te) in enumerate(zip(w["word"], w["train_count"].tolist(), w["test_count"].tolist())):
            ex = {"input": word, "output": str(te), "metadata_train_count": tr}
            for k, v in text.items():
                ex[k] = v[i]
            examples.append(ex)
        datasets.append({"dataset": label, "examples": examples})

    def records(df: pd.DataFrame, drop: tuple[str, ...] = ()) -> list[dict]:
        return df[[c for c in df.columns if not c.startswith(drop)]].to_dict("records") if drop else df.to_dict("records")

    manifest = config.read_json(config.manifest_path(st.mode), default={}) or {}
    short = {k: v for k, v in manifest.items() if k != "corpora"}
    short["corpora"] = {
        c: _strip_lists(v) for c, v in (manifest.get("corpora") or {}).items()}
    drop = ("status_", "selected_", "other_crossings_")
    metadata: dict[str, Any] = {
        "method_name": "SentencePiece BPE vs unigram tokenizer under isolated-word n-gram models",
        "description": "Held-out bits per word token of Kneser-Ney (primary) and Witten-Bell (robustness) n-gram "
                       "models over subword pieces, compared at matched numbers of stored n-grams.",
        "gap_definition": "G = CE_test(BPE) - CE_test(unigram), bits per word token; positive = unigram better.",
        "mode": st.mode,
        "predict_fields": "predict_* are log2 P(word) of replicate 0 (Kneser-Ney); output is the test count.",
        "budgets_stored_ngrams": list(cfg.BUDGETS),
        "vocabulary_grid": list(cfg.V_GRID),
        "piece_orders": list(cfg.PIECE_ORDERS),
        "char_orders": list(cfg.CHAR_ORDERS),
        "replicates_per_corpus": len(config.REPS),
        "n_units_available": len(st.units),
        "contrasts": records(primary, drop),
        "verdicts": records(primary[["corpus", "smoother", "contrast", "verdict", "n_replicates", "mean_gap_bits"]]),
        "yardstick": records(yard),
        "predictions_check": records(preds),
        "checks": config.read_checks(st.mode),
        "toy_tests": config.read_json(config.WS / "results" / "toy_tests.json", default={}),
        "FIXED_HERE": FIXED_HERE,
        "versions": config.library_versions(),
        "predictions_sha256": config.predictions_sha256(),
        "data_manifest_summary": short,
    }
    metadata.update({name: records(df) for name, df in tables.items()})  # NaN is written as null
    metadata["kept_on_run_volume_not_published"] = ["logs/", "test_run/logs/", "scratch/SPEC.md",
                                                  "scratch/dev/", "scratch/brief/"]
    extra = config.read_json(st.paths.RES / "summary_text.json", default=None)
    if extra:
        for k in ("summary", "deviations", "description", "predict_fields"):
            if k in extra:
                metadata[k] = extra[k]
    out = st.paths.root / "method_out.json"
    config.atomic_write_json(out, {"metadata": metadata, "datasets": datasets}, indent=None)
    logger.info(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def _strip_lists(obj: Any) -> Any:
    """Data manifest without its long id lists (replaced by their lengths)."""
    if isinstance(obj, dict):
        return {k: _strip_lists(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return f"list of {len(obj)} items" if len(obj) > 20 else [_strip_lists(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _series(label: str, x: Sequence[float], y: Sequence[float]) -> dict | None:
    pts = [(float(a), float(b)) for a, b in zip(x, y) if a == a and b == b]
    return {"label": label, "x": [a for a, _ in pts], "values": [b for _, b in pts]} if pts else None


def _line(title: str, xlabel: str, ylabel: str, series: list, **kw: Any) -> dict | None:
    series = [s for s in series if s]
    if not series:
        return None
    ys = [v for s in series for v in s["values"]]
    span = (max(ys) - min(ys)) or 1.0  # head-room so the legend does not sit on data or tick labels
    return {"type": "line", "title": title, "xlabel": xlabel, "ylabel": ylabel, "series": series,
            "ylim": [min(ys) - 0.06 * span, max(ys) + 0.28 * span], **kw}


def render(st: Store, name: str, spec: dict) -> bool:
    fig_dir = st.paths.RES / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{name}.json"
    config.atomic_write_json(path, spec)
    if not Path(CHART_GEN).is_file():
        logger.info(f"figure {name}: spec written, CHART_GEN not set so nothing rendered")
        return False
    r = subprocess.run([CHART_PYTHON, CHART_GEN, "--spec", str(path), "--out", str(fig_dir / name)],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        logger.warning(f"figure {name} failed: {(r.stdout + r.stderr)[-1500:]}")
    return r.returncode == 0


def figures(st: Store, curve: pd.DataFrame, eq: pd.DataFrame, primary: pd.DataFrame, yard: pd.DataFrame) -> None:
    cfg = st.cfg
    names = {"wikitext": "WikiText", "gutenberg": "Gutenberg"}
    for corpus in config.CORPORA:
        c = curve[(curve.corpus == corpus) & (curve.smoother == "kn")]
        left = []
        for n in (2, 3):
            d = c[(c.ngram_order == n) & (c.n_replicates_attainable > 0)]
            d = d[d.n_replicates_attainable == d.n_replicates_attainable.max()]
            left.append(_series(f"order {n}", d.budget_stored_ngrams, d.mean_gap_bits))
        right = []
        for n in (1, 2, 3):
            if not len(eq):
                break
            d = eq[(eq.corpus == corpus) & (eq.smoother == "kn") & (eq.ngram_order == n)]
            d = d[d.n_replicates == d.n_replicates.max()]
            right.append(_series(f"order {n}", d.vocab_size, d.mean_gap_bits))
        panels = [_line("Matched size", "Stored n-grams", "Gap: BPE minus unigram (bits per word)", left, logx=True),
                  _line("Equal vocabulary", "Vocabulary size V", "Gap: BPE minus unigram (bits per word)", right, logx=True)]
        panels = [p for p in panels if p]
        if panels:  # stacked, so each legend has the full text width
            for p in panels:
                p["ylabel"] = "BPE minus unigram (bits)"
            render(st, f"fig1_gap_{corpus}", {"type": "panel", "ncols": 1, "aspect": "1:1", "panels": panels})

        y = yard[(yard.corpus == corpus) & (yard.smoother == "kn")]
        if len(y):
            series = []
            for lbl, col in (("characters", "ce_char_largest_order_within_budget"), ("BPE best", "ce_bpe_best"),
                             ("unigram best", "ce_unigram_best"),
                             ("lookup table", "ce_lookup_table_witten_bell_chars")):
                if y[col].notna().all():
                    series.append({"label": lbl, "values": [round(float(v), 3) for v in y[col]]})
            if series:
                render(st, f"fig3_budgets_{corpus}", {
                    "type": "bar", "title": f"{names[corpus]}: cross-entropy at each budget",
                    "xlabel": "Budget (stored n-grams)", "ylabel": "Cross-entropy (bits per word)", "aspect": "16:9",
                    "categories": [f"{int(b):,}" for b in y.budget_stored_ngrams], "series": series})

        panels = []
        for n in (2, 3):
            series = []
            for tok in TOKS:
                by_v: dict[int, list] = {}
                for rep in config.REPS:
                    for p in st.points(corpus, rep, tok, n, "kn", "main"):
                        by_v.setdefault(p["V"], []).append((p["S"], p["ce_test"]))
                if by_v:
                    most = max(len(v) for v in by_v.values())
                    pts = [np.mean(v, axis=0) for _, v in sorted(by_v.items()) if len(v) == most]
                    series.append(_series("BPE" if tok == "bpe" else "unigram", [p[0] for p in pts], [p[1] for p in pts]))
            us = [u for r in config.REPS if (u := st.unit(corpus, r, "char", 27)) is not None]
            if us:
                S_char = np.mean([u["S"] for u in us], axis=0)
                keep = S_char >= (3000 if st.mode == "full" else 300)  # orders 1-2 are far off the comparison range
                series.append(_series("characters", S_char[keep], np.mean([u["ce_test"][0] for u in us], axis=0)[keep]))
            p = _line(f"Piece order {n}", "Stored n-grams", "Cross-entropy (bits per word)", series, logx=True)
            if p:
                panels.append(p)
        if panels:
            render(st, f"fig4_curves_{corpus}", {"type": "panel", "ncols": 1, "aspect": "1:1" if len(panels) == 2 else "16:9",
                                                 "panels": panels})

    panels = []
    for corpus in config.CORPORA:
        d = primary[(primary.corpus == corpus) & (primary.smoother == "kn") & primary.ci95_low.notna()]
        if not len(d):
            continue
        cats = [f"{'order ' + r.split('_')[1][1:] if r.startswith('fixed') else 'best'}, "
                f"{int(r.rsplit('B', 1)[1]):,}" for r in d.contrast]
        panels.append({"type": "forest", "title": names[corpus], "xlabel": "BPE minus unigram (bits per word)",
                       "null_line": 0.0, "categories": cats,
                       "series": [{"values": d.mean_gap_bits.tolist(),
                                   "errors": ((d.ci95_high - d.ci95_low) / 2).tolist()}]})
    if panels:
        render(st, "fig2_primary_forest", {"type": "panel", "ncols": 1, "aspect": "4:3", "panels": panels}
               if len(panels) > 1 else panels[0])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run(mode: str) -> None:
    st = Store(mode)
    st.paths.ensure("RES")
    err = interpolation_self_test()
    config.add_check(mode, "interpolation_endpoints", err, 1e-12, err <= 1e-12,
                     "interpolation returns the endpoint values at S=B, never extrapolates or bridges a missing V")
    cells_table(st)
    cells = all_cells(st)
    primary = primary_table(st, cells)
    dev_curve_end(st)
    eq, curve = equal_v_and_matched(st)
    tables = {"interp_sensitivity": interp_sensitivity(st, primary),
              "fixed_yardstick": fixed_yardstick(st, cells),
              "compressed_contrasts": compressed_contrasts(st)}
    dec_err = decomposition(st, cells)
    dec_csv = st.paths.RES / "decomposition.csv"
    dec_df = pd.read_csv(dec_csv) if dec_csv.stat().st_size > 1 else pd.DataFrame()
    dec_ce_err = float((dec_df.gap_bits - dec_df.gap_from_unit_ce_bits).abs().max()) if len(dec_df) else 0.0
    config.add_check(mode, "decomposition_additivity", dec_err, 1e-9, dec_err <= 1e-9,
                     "max |sum of word-group parts - gap| bits, gap = frequency-weighted per-word loss difference "
                     f"(log2 P stored as float32); max |that gap - gap from the units' float64 test CE| = {dec_ce_err:.1e} bits")
    lookup = lookup_models(st)
    yard = yardstick(st, cells, lookup)
    unseen_table(st, cells)
    correlations(st, cells)
    tables["training_size"] = training_size(st, cells)
    tables["dsep"] = dsep_table(st, cells)
    preds = predictions_check(st, primary, eq)
    pilot_sanity(st)
    n_inc = int((primary.verdict == "incomplete").sum())
    config.add_check(mode, "incomplete_contrasts", n_inc, 0, n_inc == 0,
                     f"of {len(primary)} primary and robustness contrasts with fewer than {len(config.REPS)} usable replicates")
    kn_wb_inspection(st)
    per_word_tables(st, cells, lookup)
    figures(st, curve, eq, primary, yard)
    method_out(st, cells, lookup, primary, yard, preds, tables)
    logger.info("analyze done")


@logger.catch(reraise=True)
def main() -> None:
    ap = argparse.ArgumentParser(description="Analysis stage.")
    ap.add_argument("--mode", required=True, choices=config.MODES)
    args = ap.parse_args()
    config.setup_logging(args.mode, "analyze")
    run(args.mode)


if __name__ == "__main__":
    main()
