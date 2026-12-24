"""Checks ngram.NGram against a dict-and-loop reference written from the formulas."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from loguru import logger

from ngram import NGram

WS = Path(__file__).resolve().parent
BOS = "<s>"


class Reference:
    """Plain-Python n-gram model. Grams are tuples; a word is (<s>, s1, ..., sL)."""

    def __init__(self, seqs: list[list[int]], V: int, counts: list[int], K: int) -> None:
        self.V, self.K = V, K
        self.words = [(BOS, *s) for s in seqs]
        self.raw = {k: {} for k in range(1, K + 1)}
        for w, c in zip(self.words, counts):
            for pos in range(1, len(w)):
                for k in range(1, min(K, pos + 1) + 1):
                    gram = w[pos - k + 1 : pos + 1]
                    self.raw[k][gram] = self.raw[k].get(gram, 0) + c
        self.cont = {}
        for k in range(1, K):
            left = defaultdict(set)
            for bigger, c in self.raw[k + 1].items():
                if c > 0:
                    left[bigger[1:]].add(bigger[0])
            self.cont[k] = {g: (c if g[0] == BOS else len(left[g])) for g, c in self.raw[k].items()}
        self._stats: dict = {}

    def stats(self, k: int, top: bool) -> dict:
        if (k, top) not in self._stats:
            table = self.raw[k] if top else self.cont[k]
            st: dict = defaultdict(lambda: [0, 0, 0, 0])
            for gram, c in table.items():
                s = st[gram[:-1]]
                s[0] += c
                if c == 1:
                    s[1] += 1
                elif c == 2:
                    s[2] += 1
                elif c >= 3:
                    s[3] += 1
            self._stats[(k, top)] = st
        return self._stats[(k, top)]

    def kn(self, word: tuple, n: int, D: np.ndarray) -> float:
        total = 0.0
        for i in range(1, len(word)):
            P = 1.0 / self.V
            for k in range(1, min(n, i + 1) + 1):
                top = k == n
                table = self.raw[k] if top else self.cont[k]
                gram = word[i - k + 1 : i + 1]
                c, N1, N2, N3 = self.stats(k, top)[gram[:-1]]
                if c > 0:
                    t = table.get(gram, 0)
                    d = [0.0, D[k - 1][0], D[k - 1][1], D[k - 1][2]]
                    P = (t - d[min(t, 3)]) / c + (d[1] * N1 + d[2] * N2 + d[3] * N3) / c * P
            total += math.log2(P)
        return total

    def wb(self, word: tuple, n: int) -> float:
        total = 0.0
        for i in range(1, len(word)):
            P = 1.0 / self.V
            for k in range(1, min(n, i + 1) + 1):
                gram = word[i - k + 1 : i + 1]
                c, N1, N2, N3 = self.stats(k, True)[gram[:-1]]
                T = N1 + N2 + N3
                if c > 0:
                    P = (self.raw[k].get(gram, 0) + T * P) / (c + T)
            total += math.log2(P)
        return total

    def S(self, n: int) -> int:
        stored = set()
        for k in range(1, n + 1):
            stored |= {g for g, c in self.raw[k].items() if c > 0}
        return len(stored)


def random_D(rng: random.Random, n: int) -> np.ndarray:
    return np.array([[rng.uniform(0.05, 0.95), rng.uniform(0.1, 1.9), rng.uniform(0.2, 2.8)]
                     for _ in range(n)])


@logger.catch(reraise=True)
def main() -> None:
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    (WS / "logs").mkdir(exist_ok=True)
    logger.add(WS / "logs" / "test_ngram.log", level="INFO")
    rng = random.Random(7)
    V, K = 8, 5
    END = V - 1  # last symbol plays '$': every word ends with it
    words: set[tuple] = set()
    while len(words) < 320:
        body = tuple(rng.choices(range(V - 1), weights=[8, 6, 4, 3, 2, 1, 1], k=rng.randint(1, 6)))
        words.add((*body, END))
    seqs = [list(w) for w in sorted(words)]
    counts = [0 if rng.random() < 0.25 else int(rng.paretovariate(1.0)) for _ in seqs]
    dev = np.array([0 if rng.random() < 0.3 else rng.randint(1, 9) for _ in seqs])
    model = NGram(seqs, V, np.array(counts), K)
    ref = Reference(seqs, V, counts, K)
    results: dict = {}

    def record(name: str, value: float, limit: float) -> None:
        results[name] = {"value": float(value), "limit": limit, "pass": bool(value <= limit)}
        logger.info(f"{name}: max error {value:.3e} (limit {limit:g}) pass={value <= limit}")

    # (a)
    err_kn = err_wb = 0.0
    wb = model.wb_logprobs(list(range(1, K + 1)))
    for n in range(1, K + 1):
        for D in (random_D(rng, n), random_D(rng, n), model.closed_form_discounts(n)):
            got = model.kn_logprobs(n, D)
            want = np.array([ref.kn(w, n, D) for w in ref.words])
            err_kn = max(err_kn, np.max(np.abs(got - want)))
        want = np.array([ref.wb(w, n) for w in ref.words])
        err_wb = max(err_wb, np.max(np.abs(wb[n] - want)))
        ce = model.dev_ce_and_grad(n, D, dev)[0]
        want_ce = -sum(c * ref.kn(w, n, D) for c, w in zip(dev, ref.words)) / dev.sum()
        err_kn = max(err_kn, abs(ce - want_ce))
    record("a_kn_vs_reference", err_kn, 1e-9)
    record("a_wb_vs_reference", err_wb, 1e-9)

    # (b) context + t for every t, added as zero-count words; P(t|context) = 2^(difference)
    contexts = [()]
    while len(contexts) < 200:
        contexts.append(tuple(rng.randrange(V - 1) for _ in range(rng.randint(0, 6))))
    extra = []
    for ctx in contexts:
        extra += [list(ctx) + [t] for t in range(V)]
    m2 = NGram(seqs + extra, V, np.array(counts + [0] * len(extra)), K)
    base = NGram(seqs + [list(c) for c in contexts], V, np.array(counts + [0] * len(contexts)), K)
    err = 0.0
    n_unseen = 0
    for n in range(1, K + 1):
        D = random_D(rng, n)
        for full, pre in ((m2.kn_logprobs(n, D), base.kn_logprobs(n, D)),
                          (m2.wb_logprobs([n])[n], base.wb_logprobs([n])[n])):
            ext = full[len(seqs):].reshape(len(contexts), V)
            cond = 2.0 ** (ext - pre[len(seqs):][:, None])
            err = max(err, np.max(np.abs(cond.sum(axis=1) - 1.0)))
    seen_hist = {(BOS, *w[:j]) for w, c in zip(seqs, counts) if c > 0 for j in range(len(w))}
    n_unseen = sum((BOS, *c) not in seen_hist for c in contexts)
    logger.info(f"(b) {len(contexts)} contexts, {n_unseen} with unseen history")
    assert n_unseen > 0
    record("b_sums_to_one", err, 1e-9)

    # (c)
    err = 0.0
    for n in range(1, K + 1):
        D = random_D(rng, n)
        grad = model.dev_ce_and_grad(n, D, dev)[1]
        h = 1e-6
        for a in range(n):
            for b in range(3):
                Dp, Dm = D.copy(), D.copy()
                Dp[a, b] += h
                Dm[a, b] -= h
                fd = (model.dev_ce_and_grad(n, Dp, dev)[0] - model.dev_ce_and_grad(n, Dm, dev)[0]) / (2 * h)
                err = max(err, abs(fd - grad[a, b]))
    record("c_gradient", err, 1e-5)

    # (d)
    err = 0.0
    covered = 0
    N = sum(counts)
    for n in range(2, K + 1):
        lp = model.ml_logprobs(n)
        for j, (s, c) in enumerate(zip(seqs, counts)):
            if c > 0 and len(s) <= n - 1:
                err = max(err, abs(lp[j] - math.log2(c / N)))
                covered += 1
        err = max(err, model.ml_check(n, np.ones(len(seqs))))
    assert covered > 50
    record("d_unsmoothed_count_over_N", err, 1e-9)

    # (e)
    record("e_S_vs_set", max(abs(model.S(n) - ref.S(n)) for n in range(1, K + 1)), 0)
    assert model.compressed_bytes(K, [str(j) for j in range(V)]) > 0

    # (f) words "0 1 $"(x3), "1 $"(x2), "0 $"(x1); $ = 2
    hseqs, hc = [[0, 1, 2], [1, 2], [0, 2]], [3, 2, 1]
    hm = NGram(hseqs, 3, np.array(hc), 3)
    bos = 3

    def table(k: int) -> dict:
        out = {}
        for j in range(len(hm.raw[k])):
            gram, cur = [], j
            for lvl in range(k, 0, -1):
                gram.append(int(hm.last[lvl][cur]))
                cur = int(hm.ctx[lvl][cur])
            if hm.raw[k][j] > 0:
                out[tuple(reversed(gram))] = float(hm.cont[k][j])
        return out

    want1 = {(0,): 1, (1,): 2, (2,): 2}  # distinct left neighbours (<s> counts as one)
    want2 = {(bos, 0): 4, (bos, 1): 2, (0, 1): 1, (1, 2): 2, (0, 2): 1}  # <s>-grams keep raw counts
    err = 0.0
    for got, want in ((table(1), want1), (table(2), want2)):
        err = max(err, math.inf if set(got) != set(want) else max(abs(got[g] - want[g]) for g in want))
    hr = Reference(hseqs, 3, hc, 3)
    D = random_D(rng, 3)
    err = max(err, np.max(np.abs(hm.kn_logprobs(3, D) - [hr.kn(w, 3, D) for w in hr.words])))
    record("f_hand_bos_raw_counts", err, 1e-9)

    # tuner: must not be worse than its start
    for n in range(1, K + 1):
        r = model.tune_kn(n, dev)
        assert r["ce_dev"] <= r["ce_dev_init"] + 1e-12, r
        assert abs(model.dev_ce_and_grad(n, r["D"], dev)[0] - r["ce_dev"]) < 1e-12
        logger.info(f"tune n={n}: {r['ce_dev_init']:.5f} -> {r['ce_dev']:.5f} nfev={r['nfev']} flag={r['flag']!r}")

    out = WS / "results" / "toy_tests.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=1))
    os.replace(tmp, out)
    if not all(r["pass"] for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
