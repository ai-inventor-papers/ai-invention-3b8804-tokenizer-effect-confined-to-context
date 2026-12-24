"""Tests of src/ngram.py against an independent dictionary-based reference. Run: python tests/test_ngram.py"""

import math
import os
import sys
import time
from collections import defaultdict

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ngram import NGramModel, exact_canonical_mass, marginal_prob_words  # noqa: E402
from symbols import SYMBOLS, build_trie  # noqa: E402


# ---------------------------------------------------------------- independent reference
class Ref:
    def __init__(self, V, n, words, weights):
        self.V, self.n, self.bos = V, n, "<s>"
        raw = [defaultdict(int) for _ in range(n + 1)]
        for word, w in zip(words, weights):
            if w == 0:
                continue
            seq = [self.bos] + list(word)
            for pos in range(1, len(seq)):
                for k in range(1, n + 1):
                    if pos - k + 1 >= 0:
                        raw[k][tuple(seq[pos - k + 1:pos + 1])] += int(w)
        self.S = sum(len(raw[k]) for k in range(1, n + 1))
        kn = [None] * (n + 1)
        kn[n] = dict(raw[n])
        for k in range(1, n):
            preds = defaultdict(set)
            for g in raw[k + 1]:
                preds[g[1:]].add(g[0])
            table = {g: len(s) for g, s in preds.items()}
            for g, v in raw[k].items():
                if k >= 2 and g[0] == self.bos:
                    table[g] = v
            kn[k] = table
        self.tables = {"kn": kn, "wb": raw}
        self.ctx = {}
        for name, tabs in self.tables.items():
            for k in range(1, n + 1):
                stats = defaultdict(lambda: [0, 0, 0, 0])  # total, N1, N2, N3+
                for g, v in tabs[k].items():
                    s = stats[g[:-1]]
                    s[0] += v
                    s[min(v, 3)] += 1
                self.ctx[name, k] = dict(stats)

    def p(self, context, t, D, smoothing):
        """P(t | context); context is a tuple of symbols that may start with '<s>'."""
        prob = 1.0 / self.V
        for k in range(1, len(context) + 2):
            h = tuple(context[len(context) - (k - 1):])
            st = self.ctx[smoothing, k].get(h)
            if st is None:
                continue
            total, n1, n2, n3 = st
            c = self.tables[smoothing][k].get(h + (t,), 0)
            if smoothing == "kn":
                d = D[k - 1]
                disc = 0.0 if c == 0 else d[min(c, 3) - 1]
                prob = (max(c - disc, 0.0) + (d[0] * n1 + d[1] * n2 + d[2] * n3) * prob) / total
            else:
                types = n1 + n2 + n3
                prob = (c + types * prob) / (total + types)
        return prob

    def word_prob(self, word, D, smoothing):
        seq = [self.bos] + list(word)
        p = 1.0
        for i, t in enumerate(word):
            level = min(self.n, i + 2)
            p *= self.p(tuple(seq[i + 1 - (level - 1):i + 1]), t, D, smoothing)
        return p


# ---------------------------------------------------------------- synthetic data
def make_pieces(rng, V):
    """The 27 single symbols plus random multi-symbol pieces ('$' only at the end)."""
    pieces = list(SYMBOLS)
    seen = set(pieces)
    letters = SYMBOLS[:8]
    while len(pieces) < V:
        s = "".join(rng.choice(list(letters), size=rng.integers(1, 5)))
        if rng.random() < 0.4:
            s += "$"
        if s not in seen:
            seen.add(s)
            pieces.append(s)
    return pieces


def make_words(rng, pieces, n_words, max_pieces=6):
    ends = np.array([i for i, p in enumerate(pieces) if p.endswith("$")])
    inner = np.array([i for i, p in enumerate(pieces) if not p.endswith("$")])
    words = []
    zi = 1.0 / np.arange(1, inner.size + 1)
    zi /= zi.sum()
    ze = 1.0 / np.arange(1, ends.size + 1)
    ze /= ze.sum()
    lengths = rng.integers(1, max_pieces + 1, size=n_words)
    body = rng.choice(inner, size=int(lengths.sum()), p=zi)
    last = rng.choice(ends, size=n_words, p=ze)
    at = 0
    for i, m in enumerate(lengths):
        words.append([int(x) for x in body[at:at + m - 1]] + [int(last[i])])
        at += m - 1
    return words


def flat(words):
    offsets = np.zeros(len(words) + 1, dtype=np.int64)
    np.cumsum([len(w) for w in words], out=offsets[1:])
    ids = np.fromiter((t for w in words for t in w), dtype=np.int32, count=int(offsets[-1]))
    return ids, offsets


def random_discounts(rng, n):
    return rng.uniform(0.05, 0.95, size=(n, 3)) * np.array([1.0, 2.0, 3.0])


def setup(rng, V, n, n_words, max_pieces=6):
    pieces = make_pieces(rng, V)
    words = make_words(rng, pieces, n_words, max_pieces)
    weights = rng.integers(0, 6, size=n_words).astype(np.int64)
    ids, offs = flat(words)
    return pieces, words, weights, NGramModel(V, n, ids, offs, weights)


# ---------------------------------------------------------------- tests
def test_reference():
    rng = np.random.default_rng(1)
    V = 60
    worst_sum = worst_word = 0.0
    for n in (1, 2, 3, 5, 7):
        pieces, words, weights, m = setup(rng, V, n, 400)
        ref = Ref(V, n, words, weights)
        assert m.S == ref.S, (n, m.S, ref.S)
        D = random_discounts(rng, n)
        test = words[:100] + make_words(rng, pieces, 100)
        ids, offs = flat(test)
        for sm in ("kn", "wb"):
            got = m.log2prob_words(ids, offs, D, sm)
            want = np.array([math.log2(ref.word_prob(w, D, sm)) for w in test])
            err = np.abs(got - want).max()
            worst_word = max(worst_word, err)
            assert err < 1e-9, (n, sm, err)
            if n > 3:
                continue
            for r in range(200):
                length = int(rng.integers(0, n))
                if r % 2 == 0:  # context taken from a training word: seen, possibly with <s>
                    w = words[int(rng.integers(len(words)))]
                    seq = [V] + w[:-1]
                    ctx = seq[:int(rng.integers(1, len(seq) + 1))]
                    ctx = ctx[max(0, len(ctx) - length):] if length else []
                else:  # random, mostly unseen
                    ctx = [int(x) for x in rng.integers(0, V, size=length)]
                    if length and r % 4 == 1:
                        ctx[0] = V
                probs = np.array([m.prob(tuple(ctx), t, D, sm) for t in range(V)])
                worst_sum = max(worst_sum, abs(probs.sum() - 1))
                assert abs(probs.sum() - 1) < 1e-12, (n, sm, ctx, probs.sum())
                t = int(rng.integers(V))
                rctx = tuple("<s>" if s == V else s for s in ctx)
                assert abs(probs[t] - ref.p(rctx, t, D, sm)) < 1e-12
        if n <= 2:
            p_start, P = m.cond_matrix(D)
            assert np.allclose(P.sum(axis=1), 1, atol=1e-12, rtol=0) and abs(p_start.sum() - 1) < 1e-12
            assert np.allclose(m.unigram_probs(D).sum(), 1, atol=1e-12, rtol=0)
            for i in range(V):
                assert abs(P[i, 3] - (m.prob((i,), 3, D, "kn") if n == 2 else m.prob((), 3, D, "kn"))) < 1e-14
    print(f"PASS 1 reference: max |sum-1|={worst_sum:.1e}, max word log2 error={worst_word:.1e}, S matches (n=1,2,3,5,7)")


def test_gradient_and_tune():
    rng = np.random.default_rng(2)
    worst = 0.0
    for n in (1, 2, 3, 5):
        # n=1 needs a sparse vocabulary: if every piece has count >= 3 the unigram gradient is exactly 0
        pieces, words, weights, m = setup(rng, 400 if n == 1 else 60, n, 200 if n == 1 else 600)
        dev = make_words(rng, pieces, 300)
        ids, offs = flat(dev)
        dw = rng.integers(0, 4, size=len(dev)).astype(np.int64)
        f = m._dev_objective(ids, offs, dw)
        x = random_discounts(rng, n).ravel()
        v, g = f(x)
        direct = -(dw @ m.log2prob_words(ids, offs, x.reshape(n, 3))) / dw.sum()
        assert abs(v - direct) < 1e-10
        h = 1e-6
        num = np.array([(f(x + h * e)[0] - f(x - h * e)[0]) / (2 * h) for e in np.eye(x.size)])
        assert np.linalg.norm(num) > 1e-4, (n, "degenerate gradient check")
        rel = np.linalg.norm(num - g) / np.linalg.norm(num)
        worst = max(worst, rel)
        assert rel < 1e-5, (n, rel)
        res = m.tune(ids, offs, dw)
        assert res["ce_dev"] <= res["ce_dev_start"]
        check = -(dw @ m.log2prob_words(ids, offs, res["discounts"])) / dw.sum()
        assert abs(check - res["ce_dev"]) < 1e-10
        print(f"  n={n}: ce_dev {res['ce_dev_start']:.5f} -> {res['ce_dev']:.5f}, evals {res['n_evals']}, "
              f"{res['optimiser']}, on_bound {len(res['on_bound'])}")
    print(f"PASS 2 gradient: max relative error={worst:.1e}; tuned ce_dev <= start")


def segmentations(s, index):
    if not s:
        yield []
        return
    for i in range(1, len(s) + 1):
        p = index.get(s[:i])
        if p is not None:
            for rest in segmentations(s[i:], index):
                yield [p] + rest


def test_marginal():
    rng = np.random.default_rng(3)
    for V in (90, 27):
        worst = 0.0
        for n in (1, 2, 3):
            pieces, words, weights, m = setup(rng, V, n, 500)
            ref = Ref(V, n, words, weights)
            D = random_discounts(rng, n)
            index = {p: i for i, p in enumerate(pieces)}
            strings = ["".join(rng.choice(list(SYMBOLS[:8]), size=rng.integers(0, 7))) + "$" for _ in range(300)]
            strings += [p for p in pieces if p.endswith("$")][:20]  # one-piece strings
            child, piece = build_trie(pieces)
            got = marginal_prob_words(m, strings, child, piece, D)
            for s, g in zip(strings, got):
                segs = list(segmentations(s, index))
                want = sum(ref.word_prob(q, D, "kn") for q in segs)
                err = abs(g - want) / want
                worst = max(worst, err)
                assert err < 1e-10, (n, s, g, want)
                if V == 27:
                    assert len(segs) == 1
        label = "all segmentations" if V > 27 else "single-symbol vocabulary"
        print(f"PASS 3 marginal ({label}): max relative error={worst:.1e}, orders 1-3")


def test_sampler():
    rng = np.random.default_rng(4)
    V, N = 40, 200000
    for n in (1, 2, 3):
        pieces, words, weights, m = setup(rng, V, n, 300)
        D = random_discounts(rng, n)
        end = np.array([p.endswith("$") for p in pieces])
        ids, offs, capped = m.sample(N, end, D, seed=11)
        ids2, offs2, _ = m.sample(N, end, D, seed=11)
        assert np.array_equal(ids, ids2) and np.array_equal(offs, offs2)
        lengths = np.diff(offs)
        assert np.all(end[ids[offs[1:] - 1]] != capped) and end[ids].sum() == N - capped.sum()

        def check(samples, p):
            freq = np.bincount(samples, minlength=V) / samples.size
            z = np.abs(freq - p) / np.sqrt(p * (1 - p) / samples.size)
            assert z.max() < 4.5, z.max()
            return z.max()

        bos = (V,) if n >= 2 else ()
        first = ids[offs[:-1]]
        z1 = check(first, np.array([m.prob(bos, t, D, "kn") for t in range(V)]))
        counts = np.bincount(first[lengths >= 2], minlength=V)
        t0 = int(np.argmax(counts))
        second = ids[offs[:-1][(lengths >= 2) & (first == t0)] + 1]
        ctx = (V, t0) if n >= 3 else ((t0,) if n == 2 else ())
        z2 = check(second, np.array([m.prob(ctx, t, D, "kn") for t in range(V)]))
        print(f"  n={n}: max z first={z1:.2f}, second={z2:.2f} ({second.size} samples)")
    print("PASS 4 sampler frequencies")


def test_canonical():
    rng = np.random.default_rng(5)
    N = 100000
    zs = []
    for V in (30, 80, 300):
        for n in (1, 2):
            pieces, words, weights, m = setup(rng, V, n, 800)
            D = random_discounts(rng, n)
            end = np.array([p.endswith("$") for p in pieces])
            A = rng.random((V, V)) < 0.85
            A1 = rng.random(V) < 0.85
            C = exact_canonical_mass(m, D, end, A, A1)
            ids, offs, capped = m.sample(N, end, D, seed=100 + V + n)
            ok = A1[ids[offs[:-1]]] & ~capped
            bad = np.zeros(ids.size, dtype=np.int64)
            bad[1:] = ~A[ids[:-1], ids[1:]]
            bad[offs[:-1]] = 0
            ok &= np.add.reduceat(bad, offs[:-1]) == 0
            chat = ok.mean()
            se = math.sqrt(C * (1 - C) / N)
            z = (chat - C) / se
            zs.append(abs(z))
            print(f"  V={V} n={n}: exact C={C:.5f} sampled={chat:.5f} z={z:+.2f} capped={int(capped.sum())}")
            assert abs(z) < 3
    print(f"PASS 5 canonical mass: max |z|={max(zs):.2f}")


def timing():
    rng = np.random.default_rng(6)
    V = 2000
    pieces = make_pieces(rng, V)
    words = make_words(rng, pieces, 100000)
    weights = rng.integers(1, 20, size=len(words)).astype(np.int64)
    ids, offs = flat(words)
    dids, doffs = flat(make_words(rng, pieces, 30000))
    dw = rng.integers(1, 5, size=30000).astype(np.int64)
    strings = ["".join(pieces[t] for t in w) for w in words]
    strings = [s for s in strings if len(s) <= 31][:75000]
    child, piece = build_trie(pieces)
    end = np.array([p.endswith("$") for p in pieces])

    def timed(label, fn):
        t = time.time()
        out = fn()
        print(f"  TIME {label}: {time.time() - t:.2f} s")
        return out

    m = timed("build (V=2000, 100k words, n=3)", lambda: NGramModel(V, 3, ids, offs, weights))
    res = timed("tune (30k dev words)", lambda: m.tune(dids, doffs, dw))
    print(f"  tune: {res['n_evals']} evals, {res['optimiser']}")
    D = res["discounts"]
    timed("log2prob_words (100k words)", lambda: m.log2prob_words(ids, offs, D))
    timed("sample 100k", lambda: m.sample(100000, end, D, seed=1))
    p = timed(f"marginal_prob_words ({len(strings)} strings)",
              lambda: marginal_prob_words(m, strings, child, piece, D))
    assert np.all(p > 0) and len(strings) == 75000


if __name__ == "__main__":
    t_all = time.time()
    failed = []
    for test in (test_reference, test_gradient_and_tune, test_marginal, test_sampler, test_canonical, timing):
        try:
            test()
        except AssertionError as e:
            import traceback
            traceback.print_exc()
            print(f"FAIL {test.__name__}: {e}")
            failed.append(test.__name__)
        sys.stdout.flush()
    print(f"total {time.time() - t_all:.1f} s; failed: {failed}")
    sys.exit(1 if failed else 0)
