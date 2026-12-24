"""Library for the primary and secondary analyses: word sets, grid units, conditional scores, size matching.

Score = conditional cross-entropy in bits within a word set. G = score(BPE) - score(unigram tokenizer);
positive = the unigram tokenizer predicts better.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from scoring import ce, fit_exponent, log2q

W = Path(__file__).resolve().parent
DATA = W / "data"
UNITS = Path(os.environ.get("UNITS_DIR", W / "scratch" / "units")).resolve()

SET_NAMES = ["W_dev", "H", "Hm_dev", "Hm", "Im_dev", "Im"]
TEST_SETS = ["H", "Hm", "Im"]
# set of the test half -> (development set the exponent is fitted on, name of the fitted exponent)
FIT = {"H": ("W_dev", "a_W"), "Hm": ("Hm_dev", "a_Wm"), "Im": ("Im_dev", "a_I")}
ALL_VS = [100, 150, 220, 330, 500, 750, 1000, 1500, 2200, 3300, 5000, 8000, 12000]
ORDERS = {"bpe": range(1, 6), "unigram": range(1, 6), "char": range(1, 8)}


@lru_cache(maxsize=None)
def load_sets(corpus: str, r: int) -> pd.DataFrame:
    """Sets table of one replicate, rows in parquet order (do not modify in place)."""
    return pd.read_parquet(DATA / f"sets_{corpus}_r{r}.parquet")


def unit_path(corpus: str, r: int, weighting: str, V) -> Path:
    tag = "char" if V == "char" else f"V{int(V)}"
    return UNITS / f"{corpus}_r{r}_{weighting}_{tag}.npz"


@lru_cache(maxsize=96)
def load_unit(corpus: str, r: int, weighting: str, V) -> dict:
    """All arrays of one grid unit (V int or 'char'); FileNotFoundError if it has not been written."""
    path = unit_path(corpus, r, weighting, V)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def available_vs(corpus: str, r: int, weighting: str) -> list[int]:
    pat = re.compile(rf"{corpus}_r{r}_{weighting}_V(\d+)\.npz")
    return sorted(int(m.group(1)) for p in UNITS.glob("*.npz") if (m := pat.fullmatch(p.name)))


class Sets:
    """Word sets of one replicate and target count, as positions into the eval words of a unit."""

    def __init__(self, corpus: str, r: int, target: str = "y"):
        df = load_sets(corpus, r)
        ev = df[df["in_W"] | df["is_partner"]].reset_index(drop=True)
        self.corpus, self.r, self.target = corpus, r, target
        self.df_eval = ev
        self.words = ev["word"].to_numpy().astype(str)
        self.length = np.char.str_len(self.words)
        in_w = ev["in_W"].to_numpy(bool)
        is_p = ev["is_partner"].to_numpy(bool)
        half = ev["half"].to_numpy()
        partner = ev["partner"].fillna("").to_numpy().astype(str)
        y = ev[target].to_numpy(np.int64)
        pos = {w: i for i, w in enumerate(self.words)}
        self.idx: dict[str, np.ndarray] = {}
        for name, h, suffix in (("W_dev", 0, "_dev"), ("H", 1, "")):
            self.idx[name] = np.flatnonzero(in_w & (half == h) & (y > 0))
            hm = np.flatnonzero(in_w & (half == h) & (partner != ""))
            im = np.array([pos[partner[i]] for i in hm], dtype=np.int64)
            # the Im members must be exactly the partners of this half
            assert len(np.unique(im)) == len(im) == int((is_p & (half == h)).sum())
            assert is_p[im].all() and (half[im] == h).all()
            keep = (y[hm] > 0) & (y[im] > 0)
            self.idx["Hm" + suffix] = hm[keep]
            self.idx["Im" + suffix] = im[keep]
        self.y = {k: y[v].astype(np.float64) for k, v in self.idx.items()}

    @staticmethod
    @lru_cache(maxsize=None)
    def get(corpus: str, r: int, target: str = "y") -> "Sets":
        return Sets(corpus, r, target)


def unit_lp(corpus, r, weighting, V, tok, n, smoother) -> tuple[int, np.ndarray]:
    """(number of stored n-grams S, log2 P of all eval words) of one model."""
    u = load_unit(corpus, r, weighting, V)
    return int(u[f"S_{tok}"][n - 1]), u[f"lp_{tok}_{smoother}"][n - 1]


@lru_cache(maxsize=None)
def _fit_model(corpus, r, weighting, V, tok, n, smoother, target) -> dict:
    sets = Sets.get(corpus, r, target)
    u = load_unit(corpus, r, weighting, V)
    assert np.array_equal(u["eval_idx"], np.flatnonzero((load_sets(corpus, r)["in_W"] |
                                                         load_sets(corpus, r)["is_partner"]).to_numpy()))
    S, lp = unit_lp(corpus, r, weighting, V, tok, n, smoother)
    out = {"S": S}
    for s, (dev, a_name) in FIT.items():
        out[a_name] = fit_exponent(lp[sets.idx[dev]], sets.y[dev])
        out[f"ce_{s}"] = ce(lp[sets.idx[s]], sets.y[s], out[a_name])
        out[f"ce_{s}_a1"] = ce(lp[sets.idx[s]], sets.y[s], 1.0)
    out["ce_Wdev"] = ce(lp[sets.idx["W_dev"]], sets.y["W_dev"], out["a_W"])
    return out


def score_model(corpus, r, weighting, V, tok, n, smoother, target="y") -> dict:
    """Scores of one model (scalars cached; per-word arrays q and lp are built on each call)."""
    out = dict(_fit_model(corpus, r, weighting, V, tok, n, smoother, target))
    sets = Sets.get(corpus, r, target)
    _, lp = unit_lp(corpus, r, weighting, V, tok, n, smoother)
    out["lp"] = {s: lp[sets.idx[s]] for s in TEST_SETS}
    out["q"] = {s: log2q(out["lp"][s], out[FIT[s][1]]) for s in TEST_SETS}
    return out


def brackets(corpus, r, weighting, smoother, tok, n, B, target="y") -> list[dict]:
    """Neighbouring available V pairs (in V order) whose S at order n brackets B."""
    vs = available_vs(corpus, r, weighting)
    S = [int(load_unit(corpus, r, weighting, v)[f"S_{tok}"][n - 1]) for v in vs]
    found = []
    for i in range(len(vs) - 1):
        s0, s1 = S[i], S[i + 1]
        if not min(s0, s1) <= B <= max(s0, s1):
            continue
        lam = 0.0 if s0 == s1 else float((np.log(B) - np.log(s0)) / (np.log(s1) - np.log(s0)))
        # an exact hit on the shared grid point was already found by the previous pair
        if lam == 0.0 and found and found[-1]["V_hi"] == vs[i] and found[-1]["lam"] == 1.0:
            continue
        found.append({"V_lo": vs[i], "V_hi": vs[i + 1], "lam": lam, "S_lo": s0, "S_hi": s1})
    return found


def matched_size(corpus, r, weighting, smoother, tok, n, B, target="y") -> dict | None:
    """Scores interpolated (linearly in ln S) to B stored n-grams; None if no V pair brackets B."""
    found = brackets(corpus, r, weighting, smoother, tok, n, B, target)
    if not found:
        return None
    for b in found:
        lo = _fit_model(corpus, r, weighting, b["V_lo"], tok, n, smoother, target)
        hi = _fit_model(corpus, r, weighting, b["V_hi"], tok, n, smoother, target)
        b["ce_Wdev"] = (1 - b["lam"]) * lo["ce_Wdev"] + b["lam"] * hi["ce_Wdev"]
    best = min(found, key=lambda b: b["ce_Wdev"])
    lam = best["lam"]
    lo = score_model(corpus, r, weighting, best["V_lo"], tok, n, smoother, target)
    hi = score_model(corpus, r, weighting, best["V_hi"], tok, n, smoother, target)

    def mix(a, b):
        return (1 - lam) * a + lam * b

    out = {k: best[k] for k in ("V_lo", "V_hi", "lam", "S_lo", "S_hi")}
    out["n_brackets"] = len(found)
    out["alternatives"] = [{k: b[k] for k in ("V_lo", "V_hi", "lam", "ce_Wdev")} for b in found if b is not best]
    for k in ("ce_Wdev", "ce_H", "ce_Hm", "ce_Im"):
        out[k] = mix(lo[k], hi[k])
    for k in ("q", "lp"):
        out[k] = {s: mix(lo[k][s], hi[k][s]) for s in TEST_SETS}
    d_lo, d_hi = abs(np.log(best["S_lo"] / B)), abs(np.log(best["S_hi"] / B))
    out["V_nearest"] = best["V_lo"] if d_lo <= d_hi else best["V_hi"]
    return out


def best_within_budget(corpus, r, weighting, smoother, tok, B, target="y") -> dict | None:
    """Grid model with S <= B and the lowest development ce_Wdev (None if no model fits the budget)."""
    vs = ["char"] if tok == "char" else available_vs(corpus, r, weighting)
    best = None
    for V in vs:
        try:
            u = load_unit(corpus, r, weighting, V)
        except FileNotFoundError:
            continue
        for n in ORDERS[tok]:
            if u[f"S_{tok}"][n - 1] > B:
                continue
            d = _fit_model(corpus, r, weighting, V, tok, n, smoother, target)["ce_Wdev"]
            if best is None or d < best[0]:
                best = (d, V, n)
    if best is None:
        return None
    _, V, n = best
    out = score_model(corpus, r, weighting, V, tok, n, smoother, target)
    out.update(V=V, n=n, V_available=vs)
    return out


def gap(q_bpe, q_uni, y) -> float:
    """CE_bpe - CE_uni = sum f * (log2Q_uni - log2Q_bpe), f = y / sum(y)."""
    y = np.asarray(y, dtype=np.float64)
    return float(np.dot(y / y.sum(), np.asarray(q_uni) - np.asarray(q_bpe)))
