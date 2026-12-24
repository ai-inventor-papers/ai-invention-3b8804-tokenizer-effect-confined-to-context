"""Tests of ngram.py and scoring.py against a plain dictionary reference implementation."""
import time
from collections import defaultdict

import ngram  # first: sets the thread variables before numpy is imported
import numpy as np
import pytest

import scoring

ORDERS = [1, 2, 3, 4, 5]


# ---------------------------------------------------------------- toy corpora
def make_corpus(case, seed=0, n_words=600):
    rng = np.random.default_rng(seed)
    if case == 'sparse':         # rare symbols and small counts: singletons, unseen unigrams
        V = 40
        p = 1.0 / np.arange(1, V + 1) ** 1.5
        words = [list(map(int, rng.choice(V, rng.integers(1, 6), p=p / p.sum())))
                 for _ in range(300)]
        x = rng.choice(4, 300, p=[0.4, 0.4, 0.1, 0.1]).astype(float)
        return words, x, V
    if case == 'chars':          # 4 letters plus end marker, one symbol per piece
        V = 5
        words = [list(map(int, rng.integers(0, 4, rng.integers(0, 7)))) + [4]
                 for _ in range(n_words)]
    else:                        # random multi-letter pieces; ids >= 8 carry the end marker
        V = 14
        words = [list(map(int, rng.integers(0, 8, rng.integers(0, 5)))) + [int(rng.integers(8, V))]
                 for _ in range(n_words)]
    x = rng.integers(0, 21, n_words).astype(float)
    x[rng.random(n_words) < 0.2] = 0.0
    return words, x, V


@pytest.fixture(params=['chars', 'pieces', 'sparse'])
def corpus(request):
    words, x, V = make_corpus(request.param)
    tables = ngram.Tables(*ngram.flatten(words), x, len(words), V)
    return words, x, V, tables


def random_D(n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.05, 0.95, (n, 3)) * np.array([1.0, 2.0, 3.0])


# ---------------------------------------------------------------- reference
class Reference:
    """P(token | context) from dictionaries. A context lists the preceding symbols, <s> = V."""

    def __init__(self, words, x, V, n, smoother, D=None):
        self.V, self.n, self.smoother, self.D = V, n, smoother, D
        raw = [defaultdict(float) for _ in range(n + 1)]
        for word, count in zip(words, x):
            if count <= 0:
                continue
            s = [V] + word
            for j in range(1, len(s)):
                for k in range(1, n + 1):
                    if j - k + 1 >= 0:
                        raw[k][tuple(s[j - k + 1:j + 1])] += count
        self.table = [defaultdict(dict) for _ in range(n + 1)]   # level -> history -> token -> count
        for k in range(1, n + 1):
            if smoother == 'wb' or k == n:
                counts = raw[k]
            else:
                counts = defaultdict(float)
                for longer in raw[k + 1]:
                    counts[longer[1:]] += 1.0
                for gram, value in raw[k].items():
                    if gram[0] == V:
                        counts[gram] = value
            for gram, value in counts.items():
                self.table[k][gram[:-1]][gram[-1]] = value

    def prob(self, token, context):
        P = 1.0 / self.V
        for k in range(1, min(self.n, len(context) + 1) + 1):
            h = tuple(context[len(context) - (k - 1):])
            cont = self.table[k].get(h)
            if not cont:
                continue
            c = sum(cont.values())
            r = cont.get(token, 0.0)
            if self.smoother == 'wb':
                T = len(cont)
                P = (r + T * P) / (c + T)
            else:
                d = self.D[k - 1]
                disc = 0.0 if r == 0 else d[min(int(r), 3) - 1]
                gamma = sum(d[min(int(v), 3) - 1] for v in cont.values())
                P = (r - disc + gamma * P) / c
        return P

    def logprob(self, word):
        s = [self.V] + word
        return sum(np.log2(self.prob(s[j], s[:j])) for j in range(1, len(s)))


def random_contexts(words, V, n, rng, count=200):
    out = [[V]]
    while len(out) < count:
        kind = len(out) % 4
        length = int(rng.integers(max(n - 1, 0), n + 3))
        if kind == 0:        # start-initial, random (often unseen)
            out.append([V] + list(map(int, rng.integers(0, V, rng.integers(0, 6)))))
        elif kind == 1:      # start-initial, taken from a word
            w = words[rng.integers(len(words))]
            out.append([V] + w[:rng.integers(len(w))])
        else:                # word-internal, at least n-1 symbols long
            out.append(list(map(int, rng.integers(0, V, length))))
    return out


# ---------------------------------------------------------------- tests
@pytest.mark.parametrize('smoother', ['kn', 'wb'])
@pytest.mark.parametrize('n', ORDERS)
def test_probabilities_sum_to_one(corpus, n, smoother):
    words, x, V, _ = corpus
    ref = Reference(words, x, V, n, smoother, random_D(n, n))
    for ctx in random_contexts(words, V, n, np.random.default_rng(n)):
        assert sum(ref.prob(v, ctx) for v in range(V)) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize('smoother', ['kn', 'wb'])
@pytest.mark.parametrize('n', ORDERS)
def test_model_sums_to_one(corpus, n, smoother):
    """Same identity through the vectorised model, using zero-weight probe words."""
    words, x, V, _ = corpus
    rng = np.random.default_rng(10 + n)
    contexts = [c[1:] for c in random_contexts(words, V, n, rng, 800) if c[:1] == [V]][:200]
    assert len(contexts) == 200
    probes = [ctx + [v] for ctx in contexts for v in range(V)]
    every = words + probes
    weights = np.concatenate([x, np.zeros(len(probes))])
    m = ngram.Model(ngram.Tables(*ngram.flatten(every), weights, len(every), V), n, smoother)
    m.logprob_words(random_D(n, n) if smoother == 'kn' else None)
    P = m._unit_probs(random_D(n, n) if smoother == 'kn' else None)
    ends = np.cumsum([len(w) for w in every]) - 1
    last = P[m.unit_of_position[ends[len(words):]]].reshape(200, V)
    np.testing.assert_allclose(last.sum(axis=1), 1.0, rtol=0, atol=1e-9)


@pytest.mark.parametrize('smoother', ['kn', 'wb'])
@pytest.mark.parametrize('n', ORDERS)
def test_matches_reference(corpus, n, smoother):
    words, x, V, tables = corpus
    D = random_D(n, 100 + n) if smoother == 'kn' else None
    lp = ngram.Model(tables, n, smoother).logprob_words(D)
    ref = Reference(words, x, V, n, smoother, D)
    zero = np.nonzero(x == 0)[0][:60]
    chosen = np.concatenate([zero, np.nonzero(x > 0)[0][:200 - len(zero)]])
    assert len(chosen) == 200
    expected = np.array([ref.logprob(words[i]) for i in chosen])
    np.testing.assert_allclose(lp[chosen], expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize('n', ORDERS)
def test_S(corpus, n):
    words, x, V, tables = corpus
    grams = set()
    for word, count in zip(words, x):
        if count > 0:
            s = [V] + word
            for j in range(1, len(s)):
                for k in range(1, n + 1):
                    if j - k + 1 >= 0:
                        grams.add(tuple(s[j - k + 1:j + 1]))
    assert tables.S(n) == len(grams)


@pytest.mark.parametrize('n', ORDERS)
def test_gradient(corpus, n):
    words, x, V, tables = corpus
    m = ngram.Model(tables, n)
    weights = np.random.default_rng(n).integers(0, 4, len(words)).astype(float)
    D = random_D(n, 200 + n)
    loss, grad = m.loss_and_grad(D, weights)
    assert loss == pytest.approx(-np.dot(weights, m.logprob_words(D)) / weights.sum(), abs=1e-10)
    num = np.zeros_like(D)
    h = 1e-6
    for i in np.ndindex(D.shape):
        up, down = D.copy(), D.copy()
        up[i] += h
        down[i] -= h
        num[i] = (m.loss_and_grad(up, weights)[0] - m.loss_and_grad(down, weights)[0]) / (2 * h)
    # On the dense corpora the true gradient can be exactly zero (saturated histories), so an
    # absolute floor is needed there; 'sparse' must satisfy the purely relative bound.
    floor = 0.0 if V == 40 else 1e-8
    if V == 40:
        assert np.linalg.norm(num) > 1e-3
    assert np.linalg.norm(grad - num) <= 1e-5 * np.linalg.norm(num) + floor


@pytest.mark.parametrize('n', ORDERS)
def test_tune(corpus, n):
    words, x, V, tables = corpus
    m = ngram.Model(tables, n)
    weights = np.random.default_rng(n).integers(0, 4, len(words)).astype(float)
    start = m.start_discounts()
    D, info = m.tune(weights)
    lo, hi = np.array(ngram.BOUNDS).T
    for value in (start, D):
        assert value.shape == (n, 3) and np.all(value >= lo) and np.all(value <= hi)
    assert info['loss_start'] == pytest.approx(m.loss_and_grad(start, weights)[0])
    assert info['loss_best'] == pytest.approx(m.loss_and_grad(D, weights)[0])
    assert info['loss_best'] <= info['loss_start']
    assert info['n_eval'] >= 1 and isinstance(info['converged'], bool)


def test_tune_wb(corpus):
    words, x, V, tables = corpus
    D, info = ngram.Model(tables, 3, 'wb').tune(x)
    assert D is None and info['n_eval'] == 0


@pytest.mark.parametrize('n', ORDERS)
def test_mass_shares(corpus, n):
    words, x, V, tables = corpus
    m = ngram.Model(tables, n)
    shares = m.mass_shares(random_D(n, n))
    assert shares.shape == (m.n_units, n + 1)
    assert m.unit_of_position.shape == tables.tok.shape
    assert np.all(shares >= 0)
    np.testing.assert_allclose(shares.sum(axis=1), 1.0, rtol=0, atol=1e-12)


def test_scoring_identities():
    rng = np.random.default_rng(3)
    lp = -rng.uniform(1, 30, 500)
    y = rng.integers(1, 100, 500).astype(float)
    f = y / y.sum()
    assert scoring.ce(lp, y, 0) == pytest.approx(np.log2(len(lp)), abs=1e-12)
    for a in rng.uniform(0, 8, 20):
        assert scoring.ce(lp, y, a) >= scoring.entropy(y) - 1e-12
    assert -np.dot(f, lp) == pytest.approx(
        scoring.ce(lp, y, 1) - np.log2(np.sum(2.0 ** lp)), abs=1e-9)
    for target in (y, np.round(2.0 ** (0.4 * lp) * 1e6) + 1):
        a = scoring.fit_exponent(lp, target)
        assert scoring.ce(lp, target, a) <= scoring.ce(lp, target, 0) + 1e-12
        assert scoring.ce(lp, target, a) <= scoring.ce(lp, target, 1) + 1e-12
    assert scoring.fit_exponent(lp, 2.0 ** (7.0 * lp)) == pytest.approx(7.0, abs=1e-3)


def test_correlations():
    rng = np.random.default_rng(4)
    z = rng.normal(size=300)
    u, v = z + rng.normal(size=300), z + rng.normal(size=300)
    assert scoring.spearman(u, u) == pytest.approx(1.0)
    assert np.isnan(scoring.spearman(u[:2], v[:2]))
    assert np.isnan(scoring.spearman(u, np.ones(300)))
    assert abs(scoring.partial_spearman(u, v, z)) < scoring.spearman(u, v)
    assert np.isnan(scoring.partial_spearman(u, v, u))


def test_speed():
    """Timing report only (run with -s)."""
    rng = np.random.default_rng(5)
    n_words, V = 150000, 1000
    lengths = 1 + rng.poisson(2.0, n_words)
    p = 1.0 / np.arange(1, V + 1)
    flat = rng.choice(V, size=int(lengths.sum()), p=p / p.sum())
    words = [s.tolist() for s in np.split(flat, np.cumsum(lengths)[:-1])]
    x = np.minimum(rng.zipf(1.8, n_words), 100000).astype(float)


    def timed(label, fn):
        t = time.perf_counter()
        out = fn()
        print(f'{label}: {time.perf_counter() - t:.3f} s')
        return out

    print(f'\nwords={n_words} positions={len(flat)} V={V}')
    arrays = timed('flatten', lambda: ngram.flatten(words))
    tables = timed('Tables(nmax=5)', lambda: ngram.Tables(*arrays, x, n_words, V, nmax=5))
    m = timed('Model(n=3)', lambda: ngram.Model(tables, 3))
    D0 = m.start_discounts()
    timed('logprob_words', lambda: m.logprob_words(D0))
    _, info = timed('tune', lambda: m.tune(x))
    print(f'units={m.n_units} {info}')
