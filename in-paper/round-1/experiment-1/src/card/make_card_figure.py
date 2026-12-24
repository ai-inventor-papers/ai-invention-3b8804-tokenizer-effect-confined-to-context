#!/usr/bin/env python3
"""Write the chart spec of the summary figure (card/figure.json) from results/primary_contrasts.csv.
The plotted value is byte pair encoding's lead over unigram, i.e. minus the gap CE(BPE) - CE(unigram)."""
import json
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parent.parent
data = pd.read_csv(WS / "results" / "primary_contrasts.csv")
data = data[data.smoother == "kn"].set_index(["corpus", "contrast"])
SOURCES = (("wikitext", "Wikipedia"), ("gutenberg", "Books"))


def panel(title, contrasts, xlabel):
    names, values, errors = [], [], []
    for corpus, source in SOURCES:
        for contrast, size in contrasts:
            row = data.loc[(corpus, contrast)]
            if pd.isna(row.mean_gap_bits) or row.n_replicates < 5:
                continue  # this size cannot be reached: no point to draw
            names.append(f"{source}, limit {size}")
            values.append(round(float(-row.mean_gap_bits), 4))
            errors.append(round(float((row.ci95_high - row.ci95_low) / 2), 4))
    return {"type": "forest", "title": title, "xlabel": xlabel, "null_line": 0.0, "xlim": [-0.3, 1.15],
            "ylabel": "Size limit\n(stored piece sequences)",
            "categories": names, "series": [{"values": values, "errors": errors}]}


spec = {
    "type": "panel", "ncols": 1, "width_in": 6.0, "aspect": "6:8.6", "font_pt": 14, "font_family": "DejaVu Sans",
    "panels": [
        panel("Same number of earlier pieces",
              (("fixed_n2_B20000", "20,000"), ("fixed_n2_B50000", "50,000"), ("fixed_n3_B200000", "200,000")), " "),
        panel("Best settings for each method",
              (("best_B20000", "20,000"), ("best_B50000", "50,000"), ("best_B200000", "200,000")),
              "Difference in bits per word\n← unigram better\nbyte pair encoding better →"),
    ],
}
(WS / "card" / "figure.json").write_text(json.dumps(spec, indent=1))
