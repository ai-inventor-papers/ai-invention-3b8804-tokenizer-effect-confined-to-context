"""Summary figure: difference in prediction error on words seen and never seen in training.

    .venv/bin/python card/figure.py

Reads results/contrasts.csv and writes card/figure.png and card/figure.pdf. Uses the house style of
the aii-data-fig-gen skill; drawn by hand because its bar type prints value labels below 14 pt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CARD = Path(__file__).resolve().parent
ROOT = CARD.parent
SKILL_SCRIPTS = Path("/ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py").parent
if not SKILL_SCRIPTS.exists():
    SKILL_SCRIPTS = next((p for base in (ROOT, ROOT.parent, ROOT.parent.parent)
                          for p in [base / "tools" / "aii-data-fig-gen" / "scripts"] if p.exists()), SKILL_SCRIPTS)
sys.path.insert(0, str(SKILL_SCRIPTS))

from chart_geometry import assert_text_is_legible  # noqa: E402
from chart_style import PALETTE, apply_house_style  # noqa: E402

FONT_PT = 15  # tick and legend text is one point smaller, so nothing is below 14 pt
GROUPS = ["words seen in training", "words never seen in training"]
SERIES = {"wikitext": "Wikipedia articles", "gutenberg": "books"}
Y_LABEL = "How much lower Unigram's prediction\nerror is than Byte Pair Encoding's\n(bits per word)"


def mean_of(table: pd.DataFrame, corpus: str, variant: str, contrast: str) -> float:
    row = table[(table.corpus == corpus) & (table.variant == variant) & (table.contrast == contrast)]
    assert len(row) == 1, (corpus, variant, contrast, len(row))
    return float(row["mean"].iloc[0])


def main() -> None:
    table = pd.read_csv(ROOT / "results" / "contrasts.csv")
    values = {c: [mean_of(table, c, "components", "G_Im_order2_50k"),
                  mean_of(table, c, "primary", "G_H_order2_50k")] for c in SERIES}

    apply_house_style(FONT_PT)
    fig, ax = plt.subplots(figsize=(6.0, 4.8), layout="constrained")
    x, width = np.arange(len(GROUPS)), 0.38
    for i, (corpus, name) in enumerate(SERIES.items()):
        bars = ax.bar(x + (i - 0.5) * width, values[corpus], width * 0.94, color=PALETTE[i], label=name)
        labels = [f"{v:.3f}".replace("-", "\u2212") for v in values[corpus]]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=FONT_PT)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, ["words seen\nin training", "words never seen\nin training"])
    assert [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()] == GROUPS
    ax.set_ylim(-0.025, 0.150)
    ax.set_ylabel(Y_LABEL, fontsize=FONT_PT - 0.5)
    ax.grid(axis="x", visible=False)
    fig.legend(loc="outside upper center", ncols=2, frameon=False, fontsize=FONT_PT - 1,
               handlelength=1.2, columnspacing=1.0)

    assert_text_is_legible(fig)
    for suffix in ("png", "pdf"):
        fig.savefig(CARD / f"figure.{suffix}", dpi=200)
    print({c: [round(v, 4) for v in values[c]] for c in values})


if __name__ == "__main__":
    main()
