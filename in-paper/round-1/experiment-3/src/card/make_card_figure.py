"""Draw the slide figure: difference in bits per word between the two methods at equal stored n-gram count."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True  # leave the skill folder untouched
sys.path.insert(0, "/ai-inventor/.claude/skills/aii-data-fig-gen/scripts")
import matplotlib.pyplot as plt  # noqa: E402
from chart_geometry import assert_text_is_legible  # noqa: E402
from chart_style import PALETTE, apply_house_style, assert_all_glyphs_rendered, assert_layout_applied  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# (corpus, model order, stored n-grams), top to bottom, in the order of figure_rows in card/labels.json.
# The last one does not exist: no book model reaches that size.
ROWS = [("wikitext", 2, 20000), ("gutenberg", 2, 20000), ("wikitext", 2, 50000), ("gutenberg", 2, 50000),
        ("wikitext", 3, 200000), ("gutenberg", 3, 200000)]
PRINTED = {("wikitext", 2, 50000), ("gutenberg", 2, 50000), ("wikitext", 3, 200000)}  # numbers quoted on the slide
FONT = 15


def main() -> None:
    d = pd.read_csv(ROOT / "results/decomposition.csv")
    d = d[(d.comparison == "matched_size") & (d.smoothing == "kn") & (d.quantity == "G")]
    labels = json.loads((ROOT / "card/labels.json").read_text())
    assert len(labels["figure_rows"]) == len(ROWS)
    points = []
    for (corpus, n, budget), label in zip(ROWS, labels["figure_rows"]):
        r = d[(d.corpus == corpus) & (d.n == n) & (d.budget_or_V == budget)]
        r = r[r["mean"].notna()]
        r = None if r.empty else r.iloc[0]
        points.append({"label": label, "corpus": corpus, "n": n, "stored_ngrams": budget,
                       "mean": None if r is None else float(r["mean"]),
                       "ci95_lo": None if r is None else float(r.ci95_lo),
                       "ci95_hi": None if r is None else float(r.ci95_hi)})
    assert [p["mean"] is None for p in points] == [False] * 5 + [True]
    (ROOT / "card/figure_spec.json").write_text(json.dumps({"points": points, "labels": labels}, indent=1))

    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        apply_house_style(base_font_pt=FONT)
        fig, ax = plt.subplots(figsize=(6.0, 6.6), layout="constrained")
        ys = list(range(len(points) - 1, -1, -1))
        for p, y in zip(points, ys):
            if p["mean"] is None:
                ax.text(0.012, y, labels["figure_missing_note"], ha="left", va="center", fontsize=14, color="0.35")
                continue
            ax.errorbar(p["mean"], y, xerr=[[p["mean"] - p["ci95_lo"]], [p["ci95_hi"] - p["mean"]]],
                        fmt="o", color=PALETTE[0], ecolor="0.2", markersize=8, capsize=4, linewidth=1.8, zorder=3)
            if (p["corpus"], p["n"], p["stored_ngrams"]) in PRINTED:
                ax.annotate(f"{abs(p['mean']):.3f}", (p["mean"], y), xytext=(0, 9), textcoords="offset points",
                            ha="center", va="bottom", fontsize=14)
        ax.axvline(0.0, color="0.4", linestyle="--", linewidth=1.2, zorder=1)
        ax.set_yticks(ys, [p["label"].replace(", ", ",\n", 1) for p in points])
        ax.set_ylim(-0.6, len(points) - 0.35)
        ax.set_xlim(-0.16, 0.23)
        ticks = [-0.1, 0.0, 0.1, 0.2]
        ax.set_xticks(ticks, [f"{abs(t):.1f}" if t else "0" for t in ticks])
        ax.set_xlabel(labels["figure_xlabel"])
        ax.grid(axis="y", visible=False)
        above = ax.get_xaxis_transform()
        ax.text(-0.006, 1.02, "← " + labels["figure_left"], transform=above, ha="right", va="bottom", fontsize=14)
        ax.text(0.012, 1.02, labels["figure_right"] + " →", transform=above, ha="left", va="bottom", fontsize=14)
        fig.canvas.draw()
        assert_text_is_legible(fig)
        fig.savefig(ROOT / "card/figure.png")
        fig.savefig(ROOT / "card/figure.pdf")
    assert_layout_applied(warned, fig)
    assert_all_glyphs_rendered(warned)
    plt.close(fig)


if __name__ == "__main__":
    main()
