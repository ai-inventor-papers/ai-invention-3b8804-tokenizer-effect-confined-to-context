"""Data figures from the result tables, drawn by the aii-data-fig-gen chart generator.

    python figures.py [--outdir results] [--figdir figures]     # run with the project venv (it renders too)

Writes <figdir>/specs/fig*.json, <figdir>/fig*.{pdf,png} and the plotted numbers as <figdir>/fig*.csv.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parent
# chart generator of the aii-data-fig-gen skill (published with the repository under tools/)
CHART_GEN = Path("/ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py")
if not CHART_GEN.exists():
    found = [p for base in (ROOT, ROOT.parent, ROOT.parent.parent)
             for p in [base / "tools" / "aii-data-fig-gen" / "scripts" / "chart_gen.py"] if p.exists()]
    CHART_GEN = found[0] if found else CHART_GEN
CORPORA = {"wikitext": "WikiText", "gutenberg": "Gutenberg"}
TOKS = {"bpe": "BPE", "unigram": "Unigram tokenizer"}
FIXED = {"order2_20k": "order 2, 20k", "order2_50k": "order 2, 50k", "order3_200k": "order 3, 200k"}
BEST = {"best_20k": "best model, 20k", "best_50k": "best model, 50k", "best_200k": "best model, 200k"}
VARIANTS = {"primary": "Kneser-Ney", "witten_bell": "Witten-Bell", "type_weighted": "type-weighted"}


def render(figdir: Path, name: str, spec: dict, data: pd.DataFrame) -> bool:
    data.to_csv(figdir / f"{name}.csv", index=False)
    path = figdir / "specs" / f"{name}.json"
    path.write_text(json.dumps(spec, indent=1, allow_nan=False))
    res = subprocess.run([sys.executable, str(CHART_GEN), "--spec", str(path),
                          "--out", str(figdir / name)], capture_output=True, text=True, timeout=300)
    if res.returncode:
        logger.error(f"{name} not rendered: {(res.stderr or res.stdout).strip()[-800:]}")
        return False
    logger.info(f"rendered {name}")
    return True


def fig1(outdir: Path, figdir: Path) -> bool:
    g = pd.read_parquet(outdir / "grid.parquet")
    g = g[(g["weighting"] == "token") & (g["smoother"] == "kn") & ((g["tokenizer"] == "char") & (g["order"] >= 2)
                                                          | (g["tokenizer"] != "char") & g["order"].isin([2, 3]))]
    d = g.groupby(["corpus", "tokenizer", "order", "V"], as_index=False).agg(
        S=("S", "mean"), ce_H=("ce_H", "mean"), n_replicates=("replicate", "nunique"))
    # a mean over fewer replicates than the others would put a step into the curve
    full = d.groupby("corpus")["n_replicates"].transform("max")
    if (d["n_replicates"] < full).any():
        logger.warning(f"fig1: {int((d['n_replicates'] < full).sum())} points with missing replicates left out")
    d = d[d["n_replicates"] == full]
    panels = []
    for c, title in CORPORA.items():
        series = []
        for order in (2, 3):
            for tok, label in TOKS.items():
                s = d[(d["corpus"] == c) & (d["tokenizer"] == tok) & (d["order"] == order)].sort_values("S")
                if len(s):
                    series.append({"label": f"{label}, order {order}", "x": s["S"].round(1).tolist(),
                                   "values": s["ce_H"].round(6).tolist()})
        # character baseline: one point per order; order 1 (27 n-grams) would only stretch the x axis
        s = d[(d["corpus"] == c) & (d["tokenizer"] == "char")].sort_values("S")
        if len(s):
            series.append({"label": "Characters, orders 2 to 7", "x": s["S"].round(1).tolist(),
                           "values": s["ce_H"].round(6).tolist()})
        if series:
            panels.append({"type": "line", "title": title, "logx": True, "series": series,
                           "xlabel": "Stored n-grams S", "ylabel": "Cross-entropy, withheld types (bits)"})
    spec = {"type": "panel", "ncols": 1, "aspect": "4:5", "panels": panels}
    return render(figdir, "fig1", spec, d)


def forest(figdir: Path, name: str, rows: pd.DataFrame, xlabel: str) -> bool:
    """rows: corpus, label, mean, ci95_lo, ci95_hi, n; one panel per corpus on a shared x range."""
    ok = rows.dropna(subset=["mean", "ci95_lo", "ci95_hi"])
    if ok.empty:
        logger.warning(f"{name} skipped: no contrast has a mean and interval")
        return False
    if len(ok) < len(rows) or ok["corpus"].nunique() < len(CORPORA):
        logger.warning(f"{name}: INCOMPLETE, {len(rows) - len(ok)} of {len(rows)} rows have no interval")
    lo, hi = min(ok["ci95_lo"].min(), 0.0), max(ok["ci95_hi"].max(), 0.0)
    pad = 0.05 * (hi - lo)
    panels = []
    for c, title in CORPORA.items():
        s = ok[ok["corpus"] == c]
        if len(s):
            panels.append({"type": "forest", "title": title, "null_line": 0.0, "xlabel": xlabel,
                           "xlim": [round(float(lo - pad), 4), round(float(hi + pad), 4)],
                           "categories": s["label"].tolist(),
                           "series": [{"values": s["mean"].round(6).tolist(),
                                       "errors": ((s["ci95_hi"] - s["ci95_lo"]) / 2).round(6).tolist()}]})
    return render(figdir, name, {"type": "panel", "ncols": 1, "aspect": "4:5", "panels": panels}, rows)


def contrast_rows(con: pd.DataFrame, variant: str, ids: list[tuple[str, str]]) -> pd.DataFrame:
    """ids: (contrast id, label)."""
    t = con[con["variant"] == variant].set_index(["corpus", "contrast"])
    return pd.DataFrame([{"corpus": c, "variant": variant, "contrast": i, "label": label,
                          **{k: t.loc[(c, i), k] for k in ("mean", "ci95_lo", "ci95_hi", "n")}}
                         for c in CORPORA for i, label in ids if (c, i) in t.index])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--figdir", default="figures")
    args = ap.parse_args()
    outdir, figdir = (ROOT / args.outdir).resolve(), (ROOT / args.figdir).resolve()
    if not figdir.is_relative_to(ROOT):
        sys.exit(f"--figdir must be inside {ROOT}")
    (figdir / "specs").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")
    logger.add(ROOT / "logs" / "figures.log", level="INFO")

    done = {"fig1": fig1(outdir, figdir)}
    con = pd.read_csv(outdir / "contrasts.csv")

    ids = [(f"G_H_{s}", f"G, {lab} n-grams") for s, lab in {**FIXED, **BEST}.items()]
    ids += [(f"I_{s}", f"I, {lab} n-grams") for s, lab in FIXED.items()]
    done["fig2"] = forest(figdir, "fig2", contrast_rows(con, "primary", ids),
                          "G or I (bits); G > 0: unigram tokenizer better")

    rows = pd.concat([contrast_rows(con, v, [(f"G_H_{s}", f"{lab}, {VARIANTS[v]}") for s, lab in FIXED.items()])
                      for v in VARIANTS], ignore_index=True)
    order = [f"{lab}, {v}" for lab in FIXED.values() for v in VARIANTS.values()]
    rows = rows.sort_values("label", key=lambda s: s.map(order.index), kind="stable")
    done["fig3"] = forest(figdir, "fig3", rows, "G (bits); G > 0: unigram tokenizer better")
    logger.info(f"figures: {done}")


if __name__ == "__main__":
    main()
