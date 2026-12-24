"""Sanity checks on grid unit files, DEVELOPMENT half only (the test half, half == 1, is never scored).

    .venv/bin/python check_smoke.py scratch/units_smoke/wikitext_r0_token_V220.npz ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import scoring

ROOT = Path(__file__).resolve().parent


def main(paths: list[str]) -> None:
    ok = True
    for p in map(Path, paths):
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        sets = pd.read_parquet(ROOT / "data" / f"sets_{meta['corpus']}_r{meta['r']}.parquet").iloc[z["eval_idx"]]
        dev = sets["half"].to_numpy() == 0
        masks = {"withheld": dev & sets["in_W"].to_numpy(), "partner": dev & sets["is_partner"].to_numpy()}
        for t in meta["n_pieces"]:
            for sm in ("kn", "wb"):
                for n in (1, 2, 3):
                    res = {}
                    for name, m in masks.items():
                        lp = z[f"lp_{t}_{sm}"][n - 1][m]
                        y = sets["y"].to_numpy()[m].astype(np.float64)
                        a = scoring.fit_exponent(lp, y)
                        res[name] = (scoring.ce(lp, y, a), a, np.log2(m.sum()))
                    (cw, aw, uw), (cp, ap, up) = res["withheld"], res["partner"]
                    good = 0 < aw < 5 and 0 < ap < 5 and cw < uw and cp < up and cp < cw
                    ok &= bool(good)
                    print(f"{p.stem} {t:7s} {sm} n={n} withheld CE={cw:.3f} a={aw:.2f} (unif {uw:.2f}) "
                          f"partner CE={cp:.3f} a={ap:.2f} (unif {up:.2f}) S={z[f'S_{t}'][n - 1]} "
                          f"{'ok' if good else 'CHECK'}")
    print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main(sys.argv[1:])
