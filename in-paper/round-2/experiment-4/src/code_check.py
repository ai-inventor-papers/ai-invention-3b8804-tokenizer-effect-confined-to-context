#!/usr/bin/env python3
"""Reference cells of round-1 WikiText replicate 0 (docs/plan.md section 6) -> results/code_check.json."""
from __future__ import annotations

import json
from pathlib import Path

import run_units  # sets the thread variables before numpy

ROOT = Path(__file__).resolve().parent
# Witten-Bell, optional encoding, V=1000: order -> (CE bits per word, stored n-grams)
EXPECTED = {
    "bpe": {1: (17.559973, 1000), 2: (13.424113, 53443), 3: (11.630798, 216733)},
    "unigram": {1: (16.873137, 1000), 2: (13.511086, 47744), 3: (11.708061, 210046)},
}


def main() -> None:
    cfg = json.loads((ROOT / "configs" / "full.json").read_text())
    cfg["data_dir"] = "data/codecheck"
    out = dict(cells=[])
    for kind, expected in EXPECTED.items():
        unit = dict(corpus="wikitext", rep=0, encoding="optional", tokenizer=kind, V=1000, variants=[])
        rows, _ = run_units.compute_unit(cfg, unit)
        for r in rows:
            if r["smoother"] != "WB":
                continue
            ce, S = expected[r["order"]]
            diff = r["ce_test"] - ce
            if kind == "bpe":
                ok = abs(diff) <= 1e-6 and r["S"] == S
            else:
                ok = abs(diff) <= 0.01 and abs(r["S"] - S) <= 0.01 * S
            out["cells"].append(dict(tokenizer=kind, order=r["order"], ce=r["ce_test"], expected=ce, diff=diff,
                                     S=r["S"], expected_S=S, **{"pass": ok}))
            print(out["cells"][-1], flush=True)
    out["all_pass"] = all(c["pass"] for c in out["cells"])
    (ROOT / "results" / "code_check.json").write_text(json.dumps(out, indent=1))
    print("all_pass", out["all_pass"])


if __name__ == "__main__":
    main()
