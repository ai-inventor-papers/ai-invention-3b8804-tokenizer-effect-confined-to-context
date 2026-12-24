"""Vectorised n-gram models (modified Kneser-Ney, Witten-Bell) over subword pieces.

Each word is a "sentence" of piece ids 0..V-1 preceded by one start symbol <s> (id V).
Models are trained on word types weighted by counts.
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

from itertools import chain

import numpy as np
from scipy.optimize import minimize

BOUNDS = ((1e-4, 1.0), (1e-4, 2.0), (1e-4, 3.0))
LN2 = np.log(2.0)


def flatten(seqs):
    """Return (tok, wid, pos): all piece ids, word index of each, 0-based position in word."""
    lengths = np.fromiter(map(len, seqs), dtype=np.int64, count=len(seqs))
    total = int(lengths.sum())
    tok = np.fromiter(chain.from_iterable(seqs), dtype=np.int64, count=total)
    wid = np.repeat(np.arange(len(seqs), dtype=np.int64), lengths)
    pos = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return tok, wid, pos


class Tables:
    """k-gram tables for k = 1..nmax. Lists are indexed by k (entry 0 unused)."""

    def __init__(self, tok, wid, pos, x, n_words, V, nmax=5):
        self.tok = np.asarray(tok, dtype=np.int64)
        self.wid = np.asarray(wid, dtype=np.int64)
        self.pos = np.asarray(pos, dtype=np.int64)
        self.x = np.asarray(x, dtype=np.float64)
        self.n_words, self.V, self.nmax = int(n_words), int(V), int(nmax)
        if self.x.shape != (self.n_words,):
            raise ValueError('x must hold one weight per word')
        tok, pos = self.tok, self.pos
        x_tok = self.x[self.wid]
        N = len(tok)
        idx = np.arange(N)

        size = nmax + 1
        self.gram = [None] * size       # per position: k-gram id, -1 if no k-gram there
        self.raw = [None] * size        # per k-gram
        self.cont = [None] * size       # per k-gram (k < nmax)
        self.ghist = [None] * size      # per k-gram: history id
        self.gstart = [None] * size     # per k-gram: begins with <s>
        self.n_hist = [0] * size
        self.n_distinct = [0] * size

        hist = np.zeros(N, dtype=np.int64)
        for k in range(1, size):
            if k == 1:
                n_hist = 1
            else:
                d = k - 1
                prev = np.full(N, self.V + 1, dtype=np.int64)
                prev[pos == d - 1] = self.V
                j = np.nonzero(pos >= d)[0]
                prev[j] = tok[j - d]
                uniq, hist = np.unique(hist * (self.V + 2) + prev, return_inverse=True)
                hist = hist.reshape(-1)
                n_hist = len(uniq)
            where = idx[pos >= k - 2]
            uniq, inv = np.unique(hist[where] * (self.V + 2) + tok[where], return_inverse=True)
            inv = inv.reshape(-1)
            G = len(uniq)
            gram = np.full(N, -1, dtype=np.int64)
            gram[where] = inv
            rep = np.zeros(G, dtype=np.int64)
            rep[inv] = where
            self.gram[k] = gram
            self.raw[k] = np.bincount(inv, weights=x_tok[where], minlength=G).astype(np.float64)
            self.ghist[k] = hist[rep]
            self.gstart[k] = pos[rep] == k - 2
            self.n_hist[k] = n_hist
            self.n_distinct[k] = int(np.count_nonzero(self.raw[k] > 0))
            if k > 1:
                # distinct k-grams with positive count, grouped by their (k-1)-gram suffix
                suffix = self.gram[k - 1][rep[self.raw[k] > 0]]
                self.cont[k - 1] = np.bincount(
                    suffix, minlength=len(self.raw[k - 1])).astype(np.float64)

    def S(self, n):
        """Number of distinct k-grams with positive count, summed over k = 1..n."""
        return int(sum(self.n_distinct[1:n + 1]))

    def adjusted(self, k, n):
        """Kneser-Ney adjusted count of every k-gram in a model of order n."""
        if k == n:
            return self.raw[k]
        return np.where(self.gstart[k], self.raw[k], self.cont[k])


class Model:
    """Order-n model. One row ("unit") per distinct (level L, L-gram) among positions.

    Per-level arrays have shape (n, n_units); row k-1 is level k. Levels above a
    unit's L have c == 0, so the recursion leaves P unchanged there.
    """

    def __init__(self, tables, n, smoother='kn'):
        if not 1 <= n <= tables.nmax:
            raise ValueError('order out of range')
        if smoother not in ('kn', 'wb'):
            raise ValueError('unknown smoother')
        self.tables, self.n, self.smoother = tables, int(n), smoother
        N = len(tables.tok)
        L = np.minimum(n, tables.pos + 2)
        g_top = np.zeros(N, dtype=np.int64)
        for k in range(1, n + 1):
            at = L == k
            g_top[at] = tables.gram[k][at]
        _, rep, inv = np.unique(g_top * (n + 1) + L, return_index=True, return_inverse=True)
        self.unit_of_position = inv.reshape(-1)
        U = self.n_units = len(rep)
        unit_L = L[rep]

        self.c = np.zeros((n, U))
        if smoother == 'kn':
            self.a = np.zeros((n, U))
            self.cls = np.zeros((n, U), dtype=np.int64)
            self.N1 = np.zeros((n, U))
            self.N2 = np.zeros((n, U))
            self.N3p = np.zeros((n, U))
        else:
            self.r = np.zeros((n, U))
            self.T = np.zeros((n, U))

        for k in range(1, n + 1):
            on = unit_L >= k
            g = tables.gram[k][rep[on]]
            h = tables.ghist[k][g]
            gh, H = tables.ghist[k], tables.n_hist[k]
            counts = tables.adjusted(k, n) if smoother == 'kn' else tables.raw[k]
            self.c[k - 1, on] = np.bincount(gh, weights=counts, minlength=H)[h]
            if smoother == 'kn':
                a = counts[g]
                self.a[k - 1, on] = a
                self.cls[k - 1, on] = np.minimum(np.ceil(a), 3).astype(np.int64)
                self.N1[k - 1, on] = np.bincount(gh[counts == 1], minlength=H)[h]
                self.N2[k - 1, on] = np.bincount(gh[counts == 2], minlength=H)[h]
                self.N3p[k - 1, on] = np.bincount(gh[counts >= 3], minlength=H)[h]
            else:
                self.r[k - 1, on] = counts[g]
                self.T[k - 1, on] = np.bincount(gh[counts > 0], minlength=H)[h]

    # ----- probabilities -----
    def _kn_arrays(self):
        return self.a, self.cls, self.c, self.N1, self.N2, self.N3p

    def _kn_forward(self, D, arrays):
        """Return P per unit after each level: shape (n+1, n_units), row 0 = 1/V."""
        a, cls, c, N1, N2, N3 = arrays
        P = np.empty((self.n + 1, a.shape[1]))
        P[0] = 1.0 / self.tables.V
        for k in range(self.n):
            disc = np.concatenate(([0.0], D[k]))[cls[k]]
            gamma = D[k, 0] * N1[k] + D[k, 1] * N2[k] + D[k, 2] * N3[k]
            seen = c[k] > 0
            P[k + 1] = np.where(seen, (a[k] - disc + gamma * P[k]) / np.where(seen, c[k], 1.0), P[k])
        return P

    def _check_D(self, D):
        D = np.asarray(D, dtype=np.float64)
        if D.shape != (self.n, 3):
            raise ValueError('D must have shape (n, 3)')
        return D

    def _unit_probs(self, D):
        if self.smoother == 'kn':
            return self._kn_forward(self._check_D(D), self._kn_arrays())[-1]
        P = np.full(self.n_units, 1.0 / self.tables.V)
        for k in range(self.n):
            seen = self.c[k] > 0
            P = np.where(seen, (self.r[k] + self.T[k] * P)
                         / np.where(seen, self.c[k] + self.T[k], 1.0), P)
        return P

    def logprob_words(self, D=None):
        """log2 P of every word."""
        lp = np.log2(self._unit_probs(D))
        return np.bincount(self.tables.wid, weights=lp[self.unit_of_position],
                           minlength=self.tables.n_words).astype(np.float64)

    # ----- discounts, loss, tuning -----
    def start_discounts(self):
        """Closed-form discounts from count-of-counts, shape (n, 3), clipped to BOUNDS.

        D_r falls back to 0.5 / 1.0 / 1.5 if any of n1..n_{r+1} is zero.
        """
        D = np.tile([0.5, 1.0, 1.5], (self.n, 1))
        for k in range(1, self.n + 1):
            a = self.tables.adjusted(k, self.n)
            nr = [np.count_nonzero(a == r) for r in (1, 2, 3, 4)]
            for r in (1, 2, 3):
                if all(nr[:r + 1]):
                    Y = nr[0] / (nr[0] + 2 * nr[1])
                    D[k - 1, r - 1] = r - (r + 1) * Y * nr[r] / nr[r - 1]
        lo, hi = np.array(BOUNDS).T
        return np.clip(D, lo, hi)

    def _weighted(self, word_weights):
        """Aggregate word weights per unit and keep only units with nonzero weight."""
        d = np.asarray(word_weights, dtype=np.float64)
        if d.shape != (self.tables.n_words,):
            raise ValueError('word_weights must hold one weight per word')
        total = d.sum()
        if not total > 0:
            raise ValueError('word_weights must have positive sum')
        w = np.bincount(self.unit_of_position, weights=d[self.tables.wid], minlength=self.n_units)
        keep = np.nonzero(w)[0]
        arrays = tuple(v[:, keep] for v in self._kn_arrays())
        return arrays, w[keep] / total

    def _loss_grad(self, D, arrays, w):
        a, cls, c, N1, N2, N3 = arrays
        P = self._kn_forward(D, arrays)
        loss = -np.dot(w, np.log2(P[-1]))
        outer = -w / (P[-1] * LN2)     # d loss / d P_L, times the back-off weights above k
        grad = np.zeros((self.n, 3))
        for k in range(self.n - 1, -1, -1):
            seen = c[k] > 0
            denom = np.where(seen, c[k], 1.0)
            scale = np.where(seen, outer / denom, 0.0)
            for j, Nj in enumerate((N1[k], N2[k], N3[k])):
                grad[k, j] = np.dot(scale, Nj * P[k] - (cls[k] == j + 1))
            gamma = D[k, 0] * N1[k] + D[k, 1] * N2[k] + D[k, 2] * N3[k]
            outer = outer * np.where(seen, gamma / denom, 1.0)
        return float(loss), grad

    def loss_and_grad(self, D, word_weights):
        """Weighted mean of -log2 P(word) and its analytic gradient (kn only)."""
        if self.smoother != 'kn':
            raise ValueError('gradient is defined for kn only')
        arrays, w = self._weighted(word_weights)
        return self._loss_grad(self._check_D(D), arrays, w)

    def tune(self, word_weights, maxfun=150):
        """Fit discounts with L-BFGS-B. Returns (D, info); (None, info) for wb."""
        if self.smoother != 'kn':
            return None, dict(n_eval=0, converged=True, message='wb has no free parameters',
                              loss_start=None, loss_best=None)
        arrays, w = self._weighted(word_weights)
        start = self.start_discounts()
        best = dict(loss=np.inf, D=start.copy())
        state = dict(n_eval=0, loss_start=None)

        def fun(z):
            D = z.reshape(self.n, 3)
            loss, grad = self._loss_grad(D, arrays, w)
            state['n_eval'] += 1
            if state['loss_start'] is None:
                state['loss_start'] = loss
            if loss < best['loss']:
                best['loss'], best['D'] = loss, D.copy()
            return loss, grad.ravel()

        def run(z0, budget):
            return minimize(fun, z0, jac=True, method='L-BFGS-B', bounds=BOUNDS * self.n,
                            options=dict(maxfun=budget))

        res = run(start.ravel(), maxfun)
        if res.status == 2 and state['n_eval'] < maxfun:    # line search failed: restart once
            res = run(best['D'].ravel(), maxfun - state['n_eval'])
        info = dict(n_eval=state['n_eval'], converged=bool(res.success), message=str(res.message),
                    loss_start=state['loss_start'], loss_best=best['loss'])
        return best['D'], info

    def mass_shares(self, D):
        """Array (n_units, n+1): share of each unit's probability from back-off levels 0..n."""
        if self.smoother != 'kn':
            raise ValueError('mass_shares is defined for kn only')
        D = self._check_D(D)
        P = self._kn_forward(D, self._kn_arrays())[-1]
        out = np.zeros((self.n_units, self.n + 1))
        above = np.ones(self.n_units)
        for k in range(self.n - 1, -1, -1):
            seen = self.c[k] > 0
            denom = np.where(seen, self.c[k], 1.0)
            disc = np.concatenate(([0.0], D[k]))[self.cls[k]]
            out[:, k + 1] = np.where(seen, above * (self.a[k] - disc) / denom, 0.0)
            gamma = D[k, 0] * self.N1[k] + D[k, 1] * self.N2[k] + D[k, 2] * self.N3p[k]
            above = above * np.where(seen, gamma / denom, 1.0)
        out[:, 0] = above / self.tables.V
        return out / P[:, None]
