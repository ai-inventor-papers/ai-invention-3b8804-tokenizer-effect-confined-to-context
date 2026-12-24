#!/usr/bin/env python3
"""Project the full run's wall time from the wikitext rep0 timing units; writes results/timing.json."""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESUME_EPOCH = 1798097706
SIZES = [150, 1000, 11000]

cfg = json.loads((ROOT / "configs/full.json").read_text())
measured = {p.stem: json.loads(p.read_text().splitlines()[0])["seconds"]
            for p in sorted((ROOT / "results/rows").glob("wikitext_r0_*.jsonl"))}

pred = {}
for enc in cfg["encodings"]:
    for tk in cfg["tokenizers"]:
        y = [measured[f"wikitext_r0_{enc}_{tk}_V{v}"] for v in SIZES]
        slope = (y[2] - y[1]) / np.log(SIZES[2] / SIZES[1])
        pred[f"{enc}|{tk}"] = {
            str(v): float(np.interp(np.log(v), np.log(SIZES), y) if v <= SIZES[2]
                          else max(y[2], y[2] + slope * np.log(v / SIZES[2])))
            for v in cfg["grid"]}

flat = [s for d in pred.values() for s in d.values()]
mean_unit = float(np.mean(flat))
char_uids = ["wikitext_r0_char27", "wikitext_r0_char52"]
rep_unit = sum(flat) + sum(measured[u] for u in char_uids)
rep_wall = rep_unit / 2
midpoint_wall = 40 * mean_unit / 2  # per corpus
grid_wall = 10 * rep_wall + 2 * midpoint_wall + 2 * 20 * mean_unit / 2
# only the timing units are already done; rows of other sizes are not credited
done = [f"wikitext_r0_{e}_{t}_V{v}" for e in cfg["encodings"] for t in cfg["tokenizers"] for v in SIZES] + char_uids
now = time.time()
end = now + grid_wall - sum(measured[u] for u in done) / 2
peak_file = ROOT / "scratch/peak_mem"

out = dict(resume_epoch=RESUME_EPOCH, now_epoch=now,
           measured=[{"uid": u, "seconds": s} for u, s in measured.items()],
           predicted_unit_seconds=pred, rep_unit_seconds=rep_unit,
           projected_rep_wall_seconds=rep_wall, midpoint_wall_seconds=midpoint_wall,
           projected_grid_wall_seconds=grid_wall, projected_end_epoch=end,
           projected_end_minus_resume_s=end - RESUME_EPOCH,
           peak_memory_bytes=int(peak_file.read_text()) if peak_file.exists() else None, cuts=[])
(ROOT / "results/timing.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k not in ("measured", "predicted_unit_seconds")}, indent=1))
