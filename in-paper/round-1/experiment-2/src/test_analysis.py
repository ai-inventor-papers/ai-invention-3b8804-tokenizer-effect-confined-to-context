"""Score identities on real grid units.  .venv/bin/python -m pytest -q test_analysis.py"""
import numpy as np
import pytest

import core
from analyse import uncond
from scoring import ce, entropy

CORPORA = ["wikitext", "gutenberg"]


def unit_or_skip(corpus, weighting="token"):
    vs = core.available_vs(corpus, 0, weighting)
    if len(vs) < 2:
        pytest.skip("fewer than two finished units")
    return vs


@pytest.mark.parametrize("corpus", CORPORA)
def test_ce_identities(corpus):
    vs = unit_or_skip(corpus)
    sets = core.Sets.get(corpus, 0)
    m = core.score_model(corpus, 0, "token", vs[0], "bpe", 2, "kn")
    for s in core.TEST_SETS:
        lp, y = m["lp"][s], sets.y[s]
        assert ce(lp, y, 0.0) == pytest.approx(np.log2(len(y)))
        for a in (0.3, 1.0, 2.0):
            assert ce(lp, y, a) >= entropy(y) - 1e-9
        assert m[f"ce_{s}"] >= entropy(y)
        M, u = uncond(lp, y)
        assert u == pytest.approx(m[f"ce_{s}_a1"] - np.log2(M))
        assert core.gap(m["q"][s], m["q"][s], y) == 0.0
        assert -np.dot(y / y.sum(), m["q"][s]) == pytest.approx(m[f"ce_{s}"])


@pytest.mark.parametrize("corpus", CORPORA)
def test_interpolated_gap_equals_aggregate_gap(corpus):
    vs = unit_or_skip(corpus)
    sets = core.Sets.get(corpus, 0)
    S = [int(core.load_unit(corpus, 0, "token", v)["S_bpe"][1]) for v in vs]
    U = [int(core.load_unit(corpus, 0, "token", v)["S_unigram"][1]) for v in vs]
    B = next((int(np.sqrt(S[i] * S[i + 1])) for i in range(len(vs) - 1)
              if max(min(S[i], S[i + 1]), min(U[i], U[i + 1])) < min(max(S[i], S[i + 1]), max(U[i], U[i + 1]))), None)
    if B is None:
        pytest.skip("no common budget on the finished units")
    b = core.matched_size(corpus, 0, "token", "kn", "bpe", 2, B)
    u = core.matched_size(corpus, 0, "token", "kn", "unigram", 2, B)
    if b is None or u is None:
        pytest.skip("not bracketed")
    for s in core.TEST_SETS:
        assert core.gap(b["q"][s], u["q"][s], sets.y[s]) == pytest.approx(b[f"ce_{s}"] - u[f"ce_{s}"])


def test_pairs_aligned():
    for corpus in CORPORA:
        sets = core.Sets.get(corpus, 0, "y_devtest")
        partner = sets.df_eval["partner"].to_numpy()
        assert (partner[sets.idx["Hm"]] == sets.words[sets.idx["Im"]]).all()
