"""Count-based n-gram word models (Kneser-Ney and Witten-Bell) over subword pieces.

Pieces are 0..V-1; the beginning-of-word symbol <s> is V. A word is a piece-id sequence.
Piece i of a word is scored at level min(n, i+2). Context code = base-(V+1) integer of the
context symbols (oldest most significant); gram key = code*V + token.
Word sets are (flat int32 ids, int64 offsets).
"""

from __future__ import annotations

import os
import sys

import numpy as np
from numba import njit
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from symbols import encode_strings  # noqa: E402

_UPPER = np.array([1.0, 2.0, 3.0])
_LOWER = 1e-6
_LN2 = np.log(2.0)


def _positions(ids, offsets, order, V):
    """All piece positions: (token, level L, codes[order, npos], word index).

    codes[k-1] is the context code at level k and is only meaningful where k <= L.
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    lengths = np.diff(offsets)
    tok = np.asarray(ids, dtype=np.int64)[offsets[0]:offsets[-1]]
    word = np.repeat(np.arange(lengths.size), lengths)
    npos = tok.size
    i = np.arange(npos) - np.repeat(offsets[:-1] - offsets[0], lengths)
    level = np.minimum(order, i + 2)
    codes = np.zeros((order, npos), dtype=np.int64)
    mult = 1
    for k in range(2, order + 1):
        d = k - 1  # distance back of the symbol added at this level
        sym = np.zeros(npos, dtype=np.int64)
        inside = np.nonzero(i >= d)[0]
        sym[inside] = tok[inside - d]
        sym[i == d - 1] = V
        sym[i < d - 1] = 0
        codes[k - 1] = codes[k - 2] + sym * mult
        mult *= V + 1
    return tok, level, codes, word


def _find(sorted_keys, query):
    """(index, found) of each query in a sorted unique array."""
    if sorted_keys.size == 0:
        return np.zeros(query.shape, dtype=np.int64), np.zeros(query.shape, dtype=bool)
    idx = np.minimum(np.searchsorted(sorted_keys, query), sorted_keys.size - 1)
    return idx, sorted_keys[idx] == query


class _Table:
    """One level of one smoothing method: sorted gram keys with counts and per-context statistics."""

    def __init__(self, keys, counts, V):
        self.keys = keys
        self.counts = counts.astype(np.float64)
        codes = keys // V
        self.ctx, start = np.unique(codes, return_index=True)
        self.start = np.append(start, keys.size).astype(np.int64)
        n = self.ctx.size
        which = np.repeat(np.arange(n), np.diff(self.start))
        self.c = np.bincount(which, weights=self.counts, minlength=n).astype(np.float64)
        self.T = np.diff(self.start).astype(np.float64)
        self.N = np.zeros((n, 3))
        for j in range(3):
            mask = self.counts == j + 1 if j < 2 else self.counts >= 3
            self.N[:, j] = np.bincount(which[mask], minlength=n)


class NGramModel:
    def __init__(self, V, order, ids, offsets, weights):
        V, order = int(V), int(order)
        assert 1 <= order <= 7 and V >= 1
        assert (V + 1) ** (order - 1) * V * 8 < 2 ** 63, "gram key overflow"
        self.V, self.order = V, order
        weights = np.asarray(weights, dtype=np.int64)
        tok, level, codes, word = _positions(ids, offsets, order, V)
        assert tok.size == 0 or (tok.min() >= 0 and tok.max() < V)
        w = weights[word]

        raw = []
        for k in range(1, order + 1):
            m = (level >= k) & (w > 0)
            keys, inv = np.unique(codes[k - 1][m] * V + tok[m], return_inverse=True)
            counts = np.bincount(inv.ravel(), weights=w[m], minlength=keys.size)
            raw.append((keys, counts))
        self.S = int(sum(keys.size for keys, _ in raw))
        self.wb = [_Table(keys, counts, V) for keys, counts in raw]

        B = V + 1
        self.kn = []
        for k in range(1, order + 1):
            if k == order:
                self.kn.append(self.wb[k - 1])
                continue
            up = raw[k][0]  # distinct (k+1)-grams
            suffix = ((up // V) % B ** (k - 1)) * V + up % V
            keys, counts = np.unique(suffix, return_counts=True)
            if k >= 2:  # k-grams starting with <s> have no predecessor: keep raw counts
                rk, rc = raw[k - 1]
                bos = (rk // V) // B ** (k - 2) == V
                keys = np.concatenate([keys, rk[bos]])
                counts = np.concatenate([counts.astype(np.float64), rc[bos]])
                o = np.argsort(keys, kind="stable")
                keys, counts = keys[o], counts[o]
                assert np.all(np.diff(keys) > 0)
            self.kn.append(_Table(keys, counts, V))
        self._numba_cache = None

    # ------------------------------------------------------------------ lookup and recursion
    def _lookup(self, tok, level, codes, smoothing):
        """Per level k: (c(ht), c(h), N[rows,3] or T); c(h)=0 for k > L or unseen context."""
        assert smoothing in ("kn", "wb")
        tables = self.kn if smoothing == "kn" else self.wb
        out = []
        for k in range(1, self.order + 1):
            t = tables[k - 1]
            code = codes[k - 1]
            ci, cf = _find(t.ctx, code)
            cf = cf & (level >= k)
            gi, gf = _find(t.keys, code * self.V + tok)
            gf = gf & cf
            cht = np.where(gf, t.counts[gi], 0.0) if t.keys.size else np.zeros(tok.size)
            ch = np.where(cf, t.c[ci], 0.0) if t.ctx.size else np.zeros(tok.size)
            if smoothing == "kn":
                extra = np.where(cf[:, None], t.N[ci], 0.0) if t.ctx.size else np.zeros((tok.size, 3))
            else:
                extra = np.where(cf, t.T[ci], 0.0) if t.ctx.size else np.zeros(tok.size)
            out.append((cht, ch, extra))
        return out

    def _recurse(self, look, n_rows, discounts, smoothing):
        P = np.full(n_rows, 1.0 / self.V)
        if smoothing == "kn":
            D = np.asarray(discounts, dtype=np.float64).reshape(self.order, 3)
        for k, (cht, ch, extra) in enumerate(look):
            active = ch > 0
            safe = np.where(active, ch, 1.0)
            if smoothing == "kn":
                Dv = np.concatenate([[0.0], D[k]])[np.minimum(cht, 3).astype(np.int64)]
                new = (np.maximum(cht - Dv, 0.0) + (extra @ D[k]) * P) / safe
            else:
                new = (cht + extra * P) / np.where(active, ch + extra, 1.0)
            P = np.where(active, new, P)
        return P

    def log2prob_words(self, ids, offsets, discounts=None, smoothing="kn"):
        tok, level, codes, word = _positions(ids, offsets, self.order, self.V)
        look = self._lookup(tok, level, codes, smoothing)
        P = self._recurse(look, tok.size, discounts, smoothing)
        return np.bincount(word, weights=np.log2(P), minlength=len(offsets) - 1).astype(np.float64)

    def prob(self, context_tuple, token, discounts=None, smoothing="kn"):
        ctx = [int(s) for s in context_tuple]
        level = len(ctx) + 1
        assert level <= self.order
        codes = np.zeros((self.order, 1), dtype=np.int64)
        for k in range(2, level + 1):
            codes[k - 1, 0] = codes[k - 2, 0] + ctx[-(k - 1)] * (self.V + 1) ** (k - 2)
        tok = np.array([token], dtype=np.int64)
        look = self._lookup(tok, np.array([level]), codes, smoothing)
        return float(self._recurse(look, 1, discounts, smoothing)[0])

    # ------------------------------------------------------------------ discounts
    def default_discounts(self):
        D = np.empty((self.order, 3))
        for k, t in enumerate(self.kn):
            n1, n2, n3, n4 = (float(np.count_nonzero(t.counts == r)) for r in (1, 2, 3, 4))
            D[k] = (0.5, 1.0, 1.5)
            if n1 > 0 and n2 > 0:
                Y = n1 / (n1 + 2 * n2)
                D[k, 0] = 1 - 2 * Y * n2 / n1
                if n3 > 0:
                    D[k, 1] = 2 - 3 * Y * n3 / n2
                    if n4 > 0:
                        D[k, 2] = 3 - 4 * Y * n4 / n3
        return np.clip(D, _LOWER, _UPPER)

    def _dev_objective(self, dev_ids, dev_offsets, dev_weights):
        """f(flat discounts) -> (CE_dev bits per word, gradient), over unique dev rows."""
        w = np.asarray(dev_weights, dtype=np.float64)
        total = w.sum()
        assert total > 0, "empty dev set"
        tok, level, codes, word = _positions(dev_ids, dev_offsets, self.order, self.V)
        pw = w[word]
        keep = np.nonzero(pw > 0)[0]
        # the level-L gram plus L determines every lower-level context
        full = codes[level[keep] - 1, keep] * self.V + tok[keep]
        _, first, inv = np.unique(full * 8 + level[keep], return_index=True, return_inverse=True)
        rows = keep[first]
        rw = np.bincount(inv.ravel(), weights=pw[keep], minlength=rows.size)
        look = self._lookup(tok[rows], level[rows], codes[:, rows], "kn")
        n, nrows, V = self.order, rows.size, self.V
        # per level: restrict to the rows whose context is seen
        compact = []
        for cht, ch, N in look:
            a = np.nonzero(ch > 0)[0]
            compact.append((a, cht[a], ch[a], N[a], np.minimum(cht[a], 3).astype(np.int64)))

        def f(x):
            D = np.asarray(x, dtype=np.float64).reshape(n, 3)
            P = np.full(nrows, 1.0 / V)
            saved = []
            for k, (a, cht, ch, N, b) in enumerate(compact):
                prev = P[a]
                gamma = N @ D[k]
                Dv = np.concatenate([[0.0], D[k]])[b]
                diff = cht - Dv
                P[a] = (np.maximum(diff, 0.0) + gamma * prev) / ch
                saved.append((prev, gamma))
            ce = -float(rw @ np.log2(P)) / total
            g = -rw / (total * _LN2 * P)
            grad = np.zeros((n, 3))
            for k in range(n - 1, -1, -1):
                a, cht, ch, N, b = compact[k]
                prev, gamma = saved[k]
                ga = g[a] / ch
                grad[k] = (ga * prev) @ N - np.bincount(b, weights=ga, minlength=4)[1:4]
                g[a] = ga * gamma
            return ce, grad.ravel()

        return f

    def tune(self, dev_ids, dev_offsets, dev_weights):
        f = self._dev_objective(dev_ids, dev_offsets, dev_weights)
        upper = np.tile(_UPPER, self.order)
        bounds = [(_LOWER, u) for u in upper]
        x0 = self.default_discounts().ravel()
        n_evals = 0
        best_f, best_x = np.inf, x0.copy()

        def fg(x):
            nonlocal n_evals, best_f, best_x
            n_evals += 1
            x = np.clip(x, _LOWER, upper)
            v, g = f(x)
            if v < best_f:
                best_f, best_x = v, x.copy()
            return v, g

        ce_start = fg(x0)[0]
        optimiser = "L-BFGS-B"
        try:
            res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxfun": 150})
            # status 1 = evaluation budget reached (not a failure); status 2 = abnormal termination
            failed = res.status not in (0, 1) or not np.isfinite(res.fun) or res.fun > ce_start
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            failed = True
        if failed:
            optimiser = "L-BFGS-B+Powell"
            minimize(lambda x: fg(x)[0], best_x.copy(), method="Powell", bounds=bounds,
                     options={"maxfev": 150})
        D = best_x.reshape(self.order, 3).copy()
        on_bound = [[k + 1, j + 1] for k in range(self.order) for j in range(3)
                    if D[k, j] - _LOWER <= 1e-9 or _UPPER[j] - D[k, j] <= 1e-9]
        return dict(discounts=D, ce_dev=float(best_f), ce_dev_start=float(ce_start),
                    n_evals=n_evals, on_bound=on_bound, optimiser=optimiser)

    # ------------------------------------------------------------------ dense views
    def unigram_probs(self, discounts):
        tok = np.arange(self.V, dtype=np.int64)
        codes = np.zeros((self.order, self.V), dtype=np.int64)
        look = self._lookup(tok, np.ones(self.V, dtype=np.int64), codes, "kn")
        return self._recurse(look, self.V, discounts, "kn")

    def cond_matrix(self, discounts):
        assert self.order <= 2
        V = self.V
        p1 = self.unigram_probs(discounts)
        if self.order == 1:
            return p1.copy(), np.tile(p1, (V, 1))
        D = np.asarray(discounts, dtype=np.float64).reshape(self.order, 3)[1]
        t = self.kn[1]
        full = np.tile(p1, (V + 1, 1))
        full[t.ctx] = ((t.N @ D) / t.c)[:, None] * p1[None, :]
        Dv = np.concatenate([[0.0], D])[np.minimum(t.counts, 3).astype(np.int64)]
        which = np.repeat(np.arange(t.ctx.size), np.diff(t.start))
        full[t.keys // V, t.keys % V] += np.maximum(t.counts - Dv, 0.0) / t.c[which]
        return full[V].copy(), full[:V]

    # ------------------------------------------------------------------ sampling
    def sample(self, n_words, end_mask, discounts, seed, max_len=60):
        D = np.asarray(discounts, dtype=np.float64).reshape(self.order, 3)
        ctx_lo = np.zeros(self.order + 1, dtype=np.int64)
        ctx, c, lo, hi, toks, cum = [], [], [], [], [], []
        base = 0
        for k, t in enumerate(self.kn):
            ctx_lo[k + 1] = ctx_lo[k] + t.ctx.size
            ctx.append(t.ctx)
            c.append(t.c)
            lo.append(t.start[:-1] + base)
            hi.append(t.start[1:] + base)
            toks.append(t.keys % self.V)
            Dv = np.concatenate([[0.0], D[k]])[np.minimum(t.counts, 3).astype(np.int64)]
            total = np.concatenate([[0.0], np.cumsum(np.maximum(t.counts - Dv, 0.0))])
            cum.append(total[1:] - np.repeat(total[t.start[:-1]], np.diff(t.start)))
            base += t.keys.size
        end_mask = np.asarray(end_mask, dtype=np.bool_)
        assert end_mask.size == self.V
        return _sample(int(n_words), int(max_len), int(seed) & 0x7FFFFFFF, self.V, self.order, end_mask,
                       ctx_lo, np.concatenate(ctx), np.concatenate(c), np.concatenate(lo),
                       np.concatenate(hi), np.concatenate(toks), np.concatenate(cum))

    def _numba_tables(self):
        """Concatenated KN tables: (key_lo, keys, counts, ctx_lo, ctx, c, N)."""
        if self._numba_cache is None:
            key_lo = np.cumsum([0] + [t.keys.size for t in self.kn]).astype(np.int64)
            ctx_lo = np.cumsum([0] + [t.ctx.size for t in self.kn]).astype(np.int64)
            self._numba_cache = (
                key_lo,
                np.concatenate([t.keys for t in self.kn]),
                np.concatenate([t.counts for t in self.kn]),
                ctx_lo,
                np.concatenate([t.ctx for t in self.kn]),
                np.concatenate([t.c for t in self.kn]),
                np.ascontiguousarray(np.concatenate([t.N for t in self.kn])),
            )
        return self._numba_cache


@njit(cache=True)
def _bsearch(a, lo, hi, x):
    """Index of x in sorted a[lo:hi], or -1."""
    end = hi
    while lo < hi:
        mid = (lo + hi) >> 1
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    if lo < end and a[lo] == x:
        return lo
    return -1


@njit(cache=True)
def _sample(n_words, max_len, seed, V, order, end_mask, ctx_lo, ctx, c, lo, hi, toks, cum):
    np.random.seed(seed)
    ids = np.empty(n_words * max_len, dtype=np.int32)
    offsets = np.zeros(n_words + 1, dtype=np.int64)
    capped = np.zeros(n_words, dtype=np.bool_)
    pos = 0
    for w in range(n_words):
        first = pos
        ended = False
        while pos - first < max_len and not ended:
            length = pos - first
            k = min(order, length + 2)
            t = -1
            while t < 0:
                if k == 0:
                    t = np.random.randint(0, V)
                    break
                code = 0
                mult = 1
                for d in range(1, k):
                    sym = ids[pos - d] if d <= length else V
                    code += sym * mult
                    mult *= V + 1
                h = _bsearch(ctx, ctx_lo[k - 1], ctx_lo[k], code)
                if h >= 0:
                    u = np.random.random() * c[h]
                    a = lo[h]
                    b = hi[h]
                    if u < cum[b - 1]:
                        while a < b:
                            mid = (a + b) >> 1
                            if cum[mid] <= u:
                                a = mid + 1
                            else:
                                b = mid
                        t = toks[a]
                        break
                k -= 1
            ids[pos] = t
            pos += 1
            ended = end_mask[t]
        capped[w] = not ended
        offsets[w + 1] = pos
    return ids[:pos].copy(), offsets, capped


def exact_canonical_mass(model, discounts, end_mask, A, A1):
    """Probability that a sequence drawn from an order 1 or 2 KN model is canonical."""
    p_start, P = model.cond_matrix(discounts)
    end_mask = np.asarray(end_mask, dtype=bool)
    A = np.asarray(A, dtype=bool)
    A1 = np.asarray(A1, dtype=bool)
    E = np.nonzero(end_mask)[0]
    N = np.nonzero(~end_mask)[0]
    total = float(np.sum(p_start[E] * A1[E]))
    if N.size:
        b = (P[np.ix_(N, E)] * A[np.ix_(N, E)]).sum(axis=1)
        M = P[np.ix_(N, N)] * A[np.ix_(N, N)]
        np.negative(M, out=M)
        M[np.diag_indices_from(M)] += 1.0
        x = np.linalg.solve(M, b)
        total += float(np.sum(p_start[N] * A1[N] * x))
    return total


@njit(cache=True)
def _kn_prob(V, D, key_lo, keys, counts, ctx_lo, ctx, c, N, ctxsym, m, token):
    """KN P(token | ctxsym[:m]) using levels 1..m+1; ctxsym is oldest first."""
    p = 1.0 / V
    code = 0
    mult = 1
    for k in range(1, m + 2):
        if k >= 2:
            code += ctxsym[m - (k - 1)] * mult
            mult *= V + 1
        h = _bsearch(ctx, ctx_lo[k - 1], ctx_lo[k], code)
        if h < 0:
            continue
        g = _bsearch(keys, key_lo[k - 1], key_lo[k], code * V + token)
        num = 0.0
        if g >= 0:
            cht = counts[g]
            b = 0 if cht < 1 else (1 if cht < 2 else (2 if cht < 3 else 3))
            num = max(cht - (D[k - 1, b - 1] if b > 0 else 0.0), 0.0)
        gamma = D[k - 1, 0] * N[h, 0] + D[k - 1, 1] * N[h, 1] + D[k - 1, 2] * N[h, 2]
        p = (num + gamma * p) / c[h]
    return p


@njit(cache=True)
def _marginal(flat, offs, child, piece, V, order, D, key_lo, keys, counts, ctx_lo, ctx, c, N):
    n_str = offs.size - 1
    out = np.zeros(n_str)
    maxlen = 0
    for s in range(n_str):
        maxlen = max(maxlen, offs[s + 1] - offs[s])
    maxe = maxlen * (maxlen + 1) // 2 + 1
    start = np.empty(maxe, dtype=np.int64)
    end = np.empty(maxe, dtype=np.int64)
    pid = np.empty(maxe, dtype=np.int64)
    ending = np.empty((maxlen + 1, maxlen + 1), dtype=np.int64)  # edges ending at each position
    n_end = np.empty(maxlen + 1, dtype=np.int64)
    a = np.empty(maxlen + 1)
    alpha1 = np.empty(maxe)
    alpha2 = np.empty((maxe, maxlen + 1))  # [e, index of predecessor e' among ending[start(e)]]
    h = np.empty(2, dtype=np.int64)
    for s in range(n_str):
        base = offs[s]
        L = offs[s + 1] - base
        ne = 0
        n_end[:] = 0
        for i in range(L):
            node = 0
            for j in range(i, L):
                node = child[node, flat[base + j]]
                if node < 0:
                    break
                if piece[node] >= 0:
                    start[ne] = i
                    end[ne] = j + 1
                    pid[ne] = piece[node]
                    ending[j + 1, n_end[j + 1]] = ne
                    n_end[j + 1] += 1
                    ne += 1
        total = 0.0
        if order == 1:
            a[:] = 0.0
            a[0] = 1.0
            for e in range(ne):  # ordered by start position
                if a[start[e]] > 0.0:
                    a[end[e]] += a[start[e]] * _kn_prob(V, D, key_lo, keys, counts, ctx_lo, ctx, c, N, h, 0, pid[e])
            total = a[L] if L > 0 else 0.0
        elif order == 2:
            for e in range(ne):
                v = 0.0
                if start[e] == 0:
                    h[0] = V
                    v = _kn_prob(V, D, key_lo, keys, counts, ctx_lo, ctx, c, N, h, 1, pid[e])
                else:
                    for i in range(n_end[start[e]]):
                        q = ending[start[e], i]
                        if alpha1[q] > 0.0:
                            h[0] = pid[q]
                            v += alpha1[q] * _kn_prob(V, D, key_lo, keys, counts, ctx_lo, ctx, c, N, h, 1, pid[e])
                alpha1[e] = v
                if end[e] == L:
                    total += v
        else:
            for e in range(ne):
                if start[e] == 0:
                    if end[e] == L:  # one-piece path
                        h[0] = V
                        total += _kn_prob(V, D, key_lo, keys, counts, ctx_lo, ctx, c, N, h, 1, pid[e])
                    continue
                for i in range(n_end[start[e]]):
                    q = ending[start[e], i]
                    v = 0.0
                    if start[q] == 0:
                        h[0] = V
                        first = _kn_prob(V, D, key_lo, keys, counts, ctx_lo, ctx, c, N, h, 1, pid[q])
                        h[1] = pid[q]
                        v = first * _kn_prob(V, D, key_lo, keys, counts, ctx_lo, ctx, c, N, h, 2, pid[e])
                    else:
                        for i2 in range(n_end[start[q]]):
                            r = ending[start[q], i2]
                            if alpha2[q, i2] > 0.0:
                                h[0] = pid[r]
                                h[1] = pid[q]
                                v += alpha2[q, i2] * _kn_prob(V, D, key_lo, keys, counts, ctx_lo, ctx, c, N, h, 2, pid[e])
                    alpha2[e, i] = v
                    if end[e] == L:
                        total += v
        out[s] = total
    return out


def marginal_prob_words(model, strings, trie_child, trie_piece, discounts):
    """P_all per string (ending in '$'): KN probability summed over all segmentations into pieces."""
    assert model.order <= 3
    flat, offs = encode_strings(list(strings))
    D = np.ascontiguousarray(np.asarray(discounts, dtype=np.float64).reshape(model.order, 3))
    return _marginal(flat, offs, np.ascontiguousarray(trie_child, dtype=np.int32),
                     np.ascontiguousarray(trie_piece, dtype=np.int32), model.V, model.order, D,
                     *model._numba_tables())
