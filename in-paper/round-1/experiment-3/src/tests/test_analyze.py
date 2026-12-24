"""Hand-made cases for matched-size interpolation and the Holm correction."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analyze  # noqa: E402


def point(V, S, CE, CE_dev=None):
    return {"V_req": V, "S": S, "CE": CE, "CE_dev": CE if CE_dev is None else CE_dev, "neglog2C": 0.1,
            "CE_canonical": CE - 0.1, "CE_all": None, "doc_loss": np.array([CE, 2 * CE]), "doc_loss_all": None}


def test_match_size_log_interpolation():
    m = analyze.match_size([point(400, 40000, 10.0), point(150, 10000, 12.0)], 20000)
    assert m["status"] == "reached" and (m["V_lo"], m["V_hi"]) == (150, 400)
    assert math.isclose(m["w"], 0.5)
    assert math.isclose(m["CE"], 11.0) and np.allclose(m["doc_loss"], [11.0, 22.0])
    assert m["CE_all"] is None and m["n_crossings"] == 1


def test_match_size_no_extrapolation_and_exact_node():
    series = [point(150, 10000, 12.0), point(400, 20000, 11.0), point(700, 40000, 10.0)]
    assert analyze.match_size(series, 50000)["status"] == "not reached"
    assert analyze.match_size(series, 5000)["status"] == "not reached"
    m = analyze.match_size(series, 20000)
    assert m["n_crossings"] == 1 and m["CE"] == 11.0


def test_match_size_multiple_crossings_takes_lowest_dev():
    # sizes go up, down, up in V order: rows must not be sorted by S
    series = [point(1, 10000, 12.0, 12.0), point(2, 40000, 11.0, 11.0), point(3, 10000, 9.0, 9.0),
              point(4, 40000, 8.0, 8.0)]
    m = analyze.match_size(series, 20000)
    assert m["n_crossings"] == 3 and (m["V_lo"], m["V_hi"]) == (3, 4)
    assert len(m["other_crossings"]) == 2


def test_holm():
    assert np.allclose(analyze.holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    adj = analyze.holm([0.5, None, 0.9])
    assert adj[1] is None and adj[0] == 1.0 and adj[2] == 1.0


def test_single_replicate_is_undecided():
    s = analyze.summarise([0.3])
    assert s["ci95_lo"] is None and s["p"] is None
    assert analyze.verdict("G", s, True, None) == "undecided"


def test_pchip_matched_size():
    # CE exactly linear in ln S: PCHIP must agree with the piecewise-linear value
    series = [point(V, S, 20.0 - math.log(S)) for V, S in ((150, 10000), (400, 20000), (700, 40000))]
    want = 20.0 - math.log(30000)
    assert math.isclose(analyze.pchip_size(series, 30000, "CE"), want)
    assert math.isclose(analyze.match_size(series, 30000)["CE"], want)
    assert analyze.pchip_size(series, 20000, "CE") == series[1]["CE"]
    assert analyze.pchip_size(series, 50000, "CE") is None and analyze.pchip_size(series, 5000, "CE") is None
    assert analyze.pchip_size(series, 30000, "CE_all") is None
    assert analyze.pchip_size([*series, point(1200, 30000, 9.0)], 30000, "CE") is None  # S not increasing
    points = {("c", 0, "kn", cond, 2, p["V_req"]): {**p, "CE": p["CE"] + shift, "CE_all": p["CE"] + shift}
              for cond, shift in (("bpe_native", 0.5), ("unigram_native", 0.0)) for p in series}
    robust = analyze.interpolation_robustness(points, analyze.matched_sizes(points))
    row = robust[(robust.budget == 20000) & (robust.quantity == "G")].iloc[0]
    assert row.k == 1 and math.isclose(row.mean_pchip, 0.5) and abs(row["diff"]) < 1e-12
    assert analyze.pchip_check(robust)["pass"] is True


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
