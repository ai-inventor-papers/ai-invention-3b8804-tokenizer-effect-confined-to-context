#!/usr/bin/env python3
"""Residual matched-size interpolation error AFTER the one midpoint round (replicate 0 of each corpus).

For every fixed cell and condition whose first midpoint check exceeded 0.01 bits, take the bracket on
the final grid (with the added vocabulary sizes), train at its geometric midpoint and compare the direct
dev / test cross-entropy with the interpolated one. Nothing is added to the grid: the extra units go to
scratch/residual/<config name>/. Usage: .venv/bin/python residual_check.py --config configs/full.json
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import run_units as R
from interp import interpolate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    no_cuts = argparse.Namespace(no_gut_32000=False, no_gut_longest=False)
    driver = R.Driver(cfg, no_cuts)
    # one folder per config: units with the same id but other data must never be reused
    extra = dict(cfg, rows_dir=f"scratch/residual/{cfg['name']}/rows", units_dir=f"scratch/residual/{cfg['name']}/units")
    out = {}
    for corpus in cfg["corpora"]:
        path = R.ROOT / cfg["out_dir"] / f"midpoint_{corpus}.json"
        if not path.exists():
            continue
        mid = json.loads(path.read_text())
        todo, units = [], {}
        for c in mid["checks"]:
            if c["within_0.01"]:
                continue
            enc, cond, n, B = c["encoding"], c["condition"], c["order"], c["B"]
            tk = "bpe" if cond == "bpe" else "unigram"
            grid = driver.grid(corpus, mid, cond)
            pts = driver.points(corpus, 0, enc, tk, cond, grid).get((n, "KN"), {})
            res = interpolate(pts, B, grid)
            if res is None:
                continue
            V_mid = round(math.sqrt(res["V_lo"] * res["V_hi"]))
            todo.append((c, res, pts, V_mid, tk))
            u = driver.unit(corpus, 0, enc, tk, V_mid, mid, cond in R.VARIANTS)
            if u["variants"] or R.make_uid(u) not in units:
                units[R.make_uid(u)] = u
        pending = [u for u in units.values() if not R.is_done(extra, u)]
        with ProcessPoolExecutor(max_workers=cfg["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(R.run_unit, [extra] * len(pending), pending))
        checks = []
        for c, res, pts, V_mid, tk in todo:
            uid = R.make_uid(dict(corpus=corpus, rep=0, encoding=c["encoding"], tokenizer=tk, V=V_mid))
            direct = next(r for r in R.read_rows(extra, uid)
                          if r["condition"] == c["condition"] and r["order"] == c["order"] and r["smoother"] == "KN")
            lo, hi = pts[res["V_lo"]], pts[res["V_hi"]]
            a = 0.0 if lo[0] == hi[0] else (math.log(direct["S"]) - math.log(lo[0])) / (math.log(hi[0]) - math.log(lo[0]))
            checks.append(dict(order=c["order"], B=c["B"], encoding=c["encoding"], condition=c["condition"],
                               V_lo=res["V_lo"], V_hi=res["V_hi"], V_mid=V_mid, first_round_d_dev=c["d_dev"],
                               d_dev=direct["ce_dev"] - ((1 - a) * lo[1] + a * hi[1]),
                               d_test=direct["ce_test"] - ((1 - a) * lo[2] + a * hi[2])))
        kept = [abs(c["d_dev"]) for c in mid["checks"] if c["within_0.01"]]
        out[corpus] = dict(checks=checks,
                           max_abs_d_dev_refined=max((abs(c["d_dev"]) for c in checks), default=None),
                           max_abs_d_test_refined=max((abs(c["d_test"]) for c in checks), default=None),
                           max_abs_d_dev_overall=max(kept + [abs(c["d_dev"]) for c in checks], default=None))
        print(corpus, {k: v for k, v in out[corpus].items() if k != "checks"}, flush=True)
    (R.ROOT / cfg["out_dir"] / "residual_interpolation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
