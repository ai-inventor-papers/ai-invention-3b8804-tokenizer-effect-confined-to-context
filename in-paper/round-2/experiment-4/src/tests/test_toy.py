"""Toy tests and real-data encoding assertions (plan testing_plan items 1 and 2).

Run: .venv/bin/python tests/test_toy.py
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tok  # noqa: E402
from interp import interpolate  # noqa: E402
from ngram import BOUNDS, NGram  # noqa: E402

SCRATCH = ROOT / "scratch" / f"test_toy_{os.getpid()}"
BOS = -1


# ---------------------------------------------------------------- synthetic data
def toy_data(n_words: int = 400, V: int = 7, seed: int = 0, rate: float = 0.5, max_count: int = 50):
    """Distinct random symbol sequences with Zipf-like train counts (some zero) and dev counts."""
    rng = random.Random(seed)
    seqs = set()
    while len(seqs) < n_words:
        seqs.add(tuple(min(int(rng.expovariate(rate)), V - 1) for _ in range(rng.randint(1, 6))))
    seqs = sorted(seqs)
    train = [0 if rng.random() < 0.25 else 1 + int(rng.paretovariate(1.0)) % max_count for _ in seqs]
    dev = [rng.choice((0, 0, 1, 2, 7)) for _ in seqs]
    return seqs, V, train, dev


def grams(seq, k):
    """Order-k grams (tuples incl. <s>) ending at each event position i >= max(k-1, 1)."""
    x = (BOS,) + tuple(seq)
    return [x[i - k + 1:i + 1] for i in range(max(k - 1, 1), len(x))]


# ---------------------------------------------------------------- n-gram tests
def test_normalisation():
    """P(. | h) sums to 1 over the V symbols for every seen context, KN and WB, orders 1-3."""
    seqs, V, train, _ = toy_data()
    rng = np.random.default_rng(1)
    for n in (1, 2, 3):
        prefixes = {}  # seen context of length n-1 (or shorter, starting with <s>) -> a training prefix
        for s, c in zip(seqs, train):
            if c:
                for i in range(len(s)):
                    x = (BOS,) + s[:i]
                    prefixes.setdefault(x[max(0, len(x) - (n - 1)):] if n > 1 else (), s[:i])
        probes = sorted({p for p in prefixes.values()} | {p + (v,) for p in prefixes.values() for v in range(V)})
        universe = list(seqs) + probes  # probes carry no training count
        m = NGram(universe, V, train + [0] * len(probes), 3)
        at = {p: len(seqs) + j for j, p in enumerate(probes)}
        randomD = np.array([[rng.uniform(*b) for b in BOUNDS] for _ in range(n)])
        tables = [m.wb_logprobs([n])[n], m.kn_logprobs(n, m.closed_form_discounts(n)), m.kn_logprobs(n, randomD),
                  m.kn_logprobs(n, [b[1] for b in BOUNDS] * n)]
        for lp in tables:
            for p in prefixes.values():
                total = sum(2.0 ** (lp[at[p + (v,)]] - lp[at[p]]) for v in range(V))
                assert abs(total - 1.0) < 1e-10, (n, p, total)
        print(f"  order {n}: {len(prefixes)} seen contexts sum to 1 (WB + 3 KN discount settings)")


def test_wb_bruteforce():
    """WB word log-probs equal a dictionary implementation."""
    seqs, V, train, _ = toy_data(seed=2)
    m = NGram(seqs, V, train, 3)
    got = m.wb_logprobs([1, 2, 3])
    counts = [defaultdict(Counter) for _ in range(4)]
    for s, c in zip(seqs, train):
        for k in (1, 2, 3):
            for g in grams(s, k):
                if c:
                    counts[k][g[:-1]][g[-1]] += c

    def prob(k, h, w):
        if k == 0:
            return 1.0 / V
        pp = prob(k - 1, h[1:], w)
        dist = counts[k].get(h, {})
        c, T = sum(dist.values()), len(dist)
        return (dist.get(w, 0) + T * pp) / (c + T) if c + T else pp

    for n in (1, 2, 3):
        for j, s in enumerate(seqs):
            x = (BOS,) + s
            want = 0.0
            for i in range(1, len(x)):
                k = min(i + 1, n)
                want += math.log2(prob(k, x[i - k + 1:i], x[i]))
            assert abs(got[n][j] - want) < 1e-9, (n, s, got[n][j], want)


def test_kn_gradient():
    """_dev_eval: CE agrees with kn_logprobs and its gradient with central differences."""
    # many rare symbols and small counts, so that every discount class occurs at order 1 too
    # (if every unigram count is >= 3 the order-1 model does not depend on D at all)
    seqs, V, train, dev = toy_data(n_words=300, V=60, seed=3, rate=0.08, max_count=2)
    m = NGram(seqs, V, train, 3)
    rng = np.random.default_rng(4)
    w = np.asarray(dev, float)
    for n in (1, 2, 3):
        levels = m._dev_problem(n, dev)
        for _ in range(3):
            D = np.array([[rng.uniform(0.2, 0.8) * b[1] for b in BOUNDS] for _ in range(n)])
            ce, grad = m._dev_eval(levels, D)
            assert abs(ce + np.dot(w, m.kn_logprobs(n, D)) / w.sum()) < 1e-10
            num = np.zeros_like(D)
            for idx in np.ndindex(D.shape):
                e = np.zeros_like(D)
                e[idx] = 1e-6
                num[idx] = (m._dev_eval(levels, D + e)[0] - m._dev_eval(levels, D - e)[0]) / 2e-6
            assert np.linalg.norm(num) > 1e-4, (n, "degenerate toy case")
            rel = np.linalg.norm(num - grad) / np.linalg.norm(num)
            assert rel < 1e-4, (n, rel)
        res = m.tune_kn(n, dev)
        assert res["ce_dev"] <= res["ce_dev_init"] + 1e-12
        print(f"  order {n}: gradient rel err {rel:.1e}, tuned dev CE {res['ce_dev']:.4f}")


def test_stored_ngrams():
    """S(n) equals a set-based count of grams with positive training count."""
    seqs, V, train, _ = toy_data(seed=5)
    m = NGram(seqs, V, train, 3)
    for n in (1, 2, 3):
        want = sum(len({g for s, c in zip(seqs, train) if c for g in grams(s, k)}) for k in range(1, n + 1))
        assert m.S(n) == want, (n, m.S(n), want)


# ---------------------------------------------------------------- interpolation
def test_interpolation():
    grid = [10, 20, 40, 80]
    pts = {10: (100, 9.0, 9.5), 20: (200, 8.0, 8.5), 40: (400, 7.0, 7.5), 80: (800, 6.0, 6.5)}
    for v, (S, dev, test) in pts.items():
        r = interpolate(pts, S, grid)
        assert r["ce_dev"] == dev and r["ce_test"] == test, (v, r)
    r = interpolate(pts, math.sqrt(200 * 400), grid)
    assert abs(r["a"] - 0.5) < 1e-12 and abs(r["ce_test"] - 8.0) < 1e-12 and (r["V_lo"], r["V_hi"]) == (20, 40)
    assert interpolate(pts, 99, grid) is None and interpolate(pts, 801, grid) is None
    # a missing grid value is never bridged
    assert interpolate({10: pts[10], 40: pts[40]}, 200, grid) is None
    # non-monotone S: several pairs, lowest DEV CE wins
    bumpy = {10: (100, 9.0, 1.0), 20: (300, 8.0, 2.0), 40: (150, 5.0, 3.0), 80: (400, 4.0, 4.0)}
    r = interpolate(bumpy, 200, grid)
    assert (r["V_lo"], r["V_hi"]) == (40, 80) and len(r["others"]) == 2
    assert all(o["ce_dev"] >= r["ce_dev"] for o in r["others"])


# ---------------------------------------------------------------- segmentation
def test_viterbi_longest_hand():
    pieces = ["a", "b", "c", "$", "ab", "bc$", "abc", "c$"]
    score = [-2.0, -2.0, -2.0, -2.0, -1.0, -1.5, -5.0, -4.0]
    pid = {p: i for i, p in enumerate(pieces)}
    # abc$: ab|c|$ = -5, a|bc$ = -3.5, abc|$ = -7, ab|c$ = -5
    assert tok.viterbi("abc$", pid, score, 3) == [0, 5]
    assert tok.longest("abc$", pid, 3) == [6, 3]
    # ab$: only ab|$ or a|b|$; banning '$' leaves nothing
    assert tok.viterbi("ab$", pid, score, 3) == [4, 3]
    assert tok.viterbi("ab$", pid, score, 3, ban=3) is None
    assert tok._viterbi_both("ab$", pid, score, 3, 3) == ([4, 3], None)
    # cc$: c|c|$ = -6 and c|c$ = -6 tie -> longer last piece
    assert tok.viterbi("cc$", pid, score, 3) == [2, 7]
    assert tok.viterbi("cc$", pid, score, 3, ban=3) == [2, 7]
    assert tok.viterbi("abd", pid, score, 3) is None and tok.longest("abd", pid, 3) is None


def test_char_seqs():
    assert tok.char_seqs(["az"], "char27") == ([[0, 25, 26]], 27)
    assert tok.char_seqs(["az", "a"], "char52") == ([[0, 51], [26]], 52)
    assert [tok.encode_word("cat", e) for e in tok.ENCODINGS] == ["cat$", "cat$", "caT"]


def test_sentencepiece_uses_counts():
    """With one merge available BPE merges the pair from the large-count row, not the most frequent rows."""
    for big, expected, other in (("ab", "ab", "cd"), ("cdx", "cd", "ab")):
        items = [(w, 1000 if w == big else 1) for w in ("ab", "cdx", "cdy", "cdz")]
        tk = tok.train(items, "separate", "bpe", 9, str(SCRATCH / f"counts_{big}"))
        assert tk.V_actual == 9 and expected in tk.pid and other not in tk.pid, (big, tk.pieces)
        assert not tk.flags["separate_fallback"]


# ---------------------------------------------------------------- real data
def wiki_counts(n_tokens: int) -> Counter:
    """Word counts of the first n_tokens cleaned words of WikiText-103 (from the local HF cache)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from download import WIKI_FILES, WIKI_REPO, WIKI_REV

    path = hf_hub_download(WIKI_REPO, WIKI_FILES[0], repo_type="dataset", revision=WIKI_REV, local_files_only=True)
    out: Counter = Counter()
    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["text"]):
        for t in batch.column(0).to_pylist():
            if t is None:
                continue
            t = t.lower().replace("@-@", " ").replace("@,@", " ").replace("@.@", " ")
            words = [w for w in re.findall("[a-z]+", t) if len(w) <= 30][:n_tokens - seen]
            out.update(words)
            seen += len(words)
            if seen >= n_tokens:
                return out
    return out


def test_real_encodings():
    """Encoding assertions (inside tok.segment) on a 100k-word WikiText sample, plus variants."""
    counts = wiki_counts(100_000)
    words = sorted(counts)
    items = [(w, counts[w]) for w in words]
    print(f"  sample: {sum(counts.values())} words, {len(words)} types")
    for enc in tok.ENCODINGS:
        for kind in tok.KINDS:
            for V in (220, 3300):
                tk = tok.train(items, enc, kind, V, str(SCRATCH / f"{enc}_{kind}_{V}"))
                seqs = tok.segment(tk, words)
                lone = sum(tk.lone_id is not None and s[-1] == tk.lone_id for s in seqs) / len(seqs)
                flags = {k: v for k, v in tk.flags.items() if v}
                msg = f"  {enc:8s} {kind:7s} V={V:5d} V_actual={tk.V_actual:5d} lone={lone:.4f} {flags}"
                assert len(seqs) == len(words) and max(map(max, seqs)) < tk.V_actual
                assert abs(tk.V_actual - V) == 0 or tk.flags["hard_vocab_limit_false"], msg
                if enc == "separate":
                    assert lone == 1.0 and not tk.flags["separate_fallback"], msg
                if enc == "fused":
                    assert tk.lone_id is None, msg
                if enc == "optional" and kind == "unigram":
                    nolone, greedy, info = tok.unigram_variants(tk, words, seqs)
                    check_variants(tk, words, seqs, nolone, greedy, info)
                    msg += f" agreement={info['viterbi_agreement']:.5f} ban_none={info['ban_none_share']:.5f}"
                print(msg, flush=True)
    for kind in tok.KINDS:
        for V in (220, 3300):
            check_missing_final(items, words, kind, V)


def check_variants(tk, words, native, nolone, greedy, info):
    """The single-pass DP equals two separate viterbi() calls on every word."""
    agree = none = 0
    for w, nat, ban_seq, g in zip(words, native, nolone, greedy):
        s = w + "$"
        free = tok.viterbi(s, tk.pid, tk.scores, tk.maxlen)
        banned = tok.viterbi(s, tk.pid, tk.scores, tk.maxlen, ban=tk.lone_id)
        assert tok._viterbi_both(s, tk.pid, tk.scores, tk.maxlen, tk.lone_id) == (free, banned), s
        assert ban_seq == (nat if banned is None else banned), s
        assert g == tok.longest(s, tk.pid, tk.maxlen) and "".join(tk.pieces[i] for i in g) == s
        assert banned is None or tk.lone_id not in ban_seq
        agree += free == nat
        none += banned is None
    assert info == dict(viterbi_agreement=agree / len(words), ban_none_share=none / len(words))
    assert info["viterbi_agreement"] >= 0.995, info


def check_missing_final(items, words, kind, V):
    """Fused training with no word ending in q, j or x must still segment such words."""
    kept = [(w, c) for w, c in items if w[-1] not in "qjx"]
    tk = tok.train(kept, "fused", kind, V, str(SCRATCH / f"missing_{kind}_{V}"))
    probe = sorted(set(words) | {"iraq", "raj", "box"})
    tok.segment(tk, probe)
    assert tk.flags["required_chars_used"] or tk.flags.get("required_chars_rejected"), tk.flags
    assert all(ch in tk.pid for ch in "QJX") and tk.V_actual == V, tk.flags
    assert tk.flags["fused_fallback_words"] > 0
    print(f"  fused without final q/j/x: {kind:7s} V={V:5d} V_actual={tk.V_actual} "
          f"{ {k: v for k, v in tk.flags.items() if v} }", flush=True)


def time_pipeline(n_tokens: int):
    """Print training, segmentation and n-gram timings at V=3300 (optional encoding)."""
    counts = wiki_counts(n_tokens)
    words = sorted(counts)
    items = [(w, counts[w]) for w in words]
    arr = np.array([counts[w] for w in words])
    dev = np.random.default_rng(0).binomial(arr, 0.1)  # stand-in development counts for timing only
    print(f"  timing sample: {n_tokens} words, {len(words)} types")
    for kind in tok.KINDS:
        t = time.perf_counter()
        tk = tok.train(items, "optional", kind, 3300, str(SCRATCH / f"time_{kind}"))
        t_train = time.perf_counter() - t
        t = time.perf_counter()
        seqs = tok.segment(tk, words)
        line = f"  {kind:7s} train {t_train:.2f}s segment {time.perf_counter() - t:.2f}s"
        if kind == "unigram":
            t = time.perf_counter()
            tok.unigram_variants(tk, words, seqs)
            line += f" variants {time.perf_counter() - t:.2f}s"
        t = time.perf_counter()
        m = NGram(seqs, tk.V_actual, arr, 3)
        line += f" | NGram build {time.perf_counter() - t:.2f}s"
        for n in (1, 2, 3):
            t = time.perf_counter()
            m.tune_kn(n, dev)
            line += f" tune{n} {time.perf_counter() - t:.2f}s"
        print(line, flush=True)


if __name__ == "__main__":
    SCRATCH.mkdir(parents=True, exist_ok=True)
    failed = []
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for fn in tests:
        t0 = time.perf_counter()
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.1f}s)", flush=True)
        except Exception as exc:  # report every failure, then exit non-zero
            import traceback

            traceback.print_exc()
            failed.append(fn.__name__)
            print(f"FAIL {fn.__name__}: {exc!r}", flush=True)
    for n_tok in [int(a) for a in sys.argv[1:]] or [100_000]:
        time_pipeline(n_tok)
    assert not list(SCRATCH.iterdir()), "temporary tokenizer files left behind"
    SCRATCH.rmdir()
    print(f"{len(tests) - len(failed)}/{len(tests)} passed" + (f"; FAILED: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
