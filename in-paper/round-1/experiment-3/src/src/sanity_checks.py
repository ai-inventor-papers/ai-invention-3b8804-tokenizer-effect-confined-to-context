"""Sanity checks on the grid rows and reference cells; writes results/checks_sanity.json (merged by analyze.py)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(name, value, limit, passed):
    return {"name": name, "value": value, "limit": limit, "pass": None if passed is None else bool(passed)}


def read_grid_rows() -> list[dict]:
    """Grid rows of all raw files; the last row per key wins."""
    rows = {}
    for f in sorted((ROOT / "results/raw").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("type") == "grid":
                rows[(r["corpus"], r["rep"], r["smoothing"], r["condition"], r["V_req"], r["n"])] = r
    return list(rows.values())


def main() -> None:
    rows = read_grid_rows()
    checks = []
    for kind, target, tol in (("bpe", 0.999, 0.01), ("unigram", 0.975, 0.015)):
        v = next(r["C"] for r in rows if (r["corpus"], r["rep"], r["smoothing"], r["condition"], r["V_req"], r["n"])
                 == ("wikitext", 0, "kn", f"{kind}_native", 1200, 2))
        checks.append(check(f"pilot_C_{kind}_order2_V1200", v, f"{target} +- {tol}", abs(v - target) <= tol))

    cells = json.loads((ROOT / "results/reference_cells.json").read_text())["cells"]
    ce = {(c["condition"], c["n"]): c["CE"] for c in cells if c["smoothing"] == "wb" and c["V"] == 1000}
    agree = sum([ce["unigram_native", 1] < ce["bpe_native", 1],
                 ce["bpe_native", 2] < ce["unigram_native", 2],
                 ce["bpe_native", 3] < ce["unigram_native", 3]])
    checks.append(check("pilot_equal_V_direction", agree, 3, agree == 3))

    d = max(abs(r["V"] - r["V_req"]) for r in rows if r["condition"] != "char")
    checks.append(check("trainer_vocabulary_size_max_abs_diff", d, 0, d == 0))

    s = max(r["seg_stats"]["share_diff_from_native"] for r in rows if r["condition"] == "unigram_viterbi")
    checks.append(check("unigram_viterbi_share_tokens_segmented_differently_max", s, None, None))

    (ROOT / "results/checks_sanity.json").write_text(json.dumps(checks, indent=1))
    for c in checks:
        print(f"{c['name']}: value={c['value']} limit={c['limit']} pass={c['pass']}")


if __name__ == "__main__":
    main()
