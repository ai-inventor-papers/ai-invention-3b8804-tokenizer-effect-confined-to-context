"""Isolated-word n-gram models over symbol sequences (vectorised numpy).

NGram(seqs, V, train_counts, K)
  seqs: one symbol-id sequence (0..V-1, without <s>) per word of the union vocabulary U.
  train_counts: int (n_words,), zeros allowed. K: highest order that can be requested.

  .n_words
  .wb_logprobs(orders) -> {n: log2 P(word)}          Witten-Bell
  .kn_logprobs(n, D[n,3]) -> log2 P(word)            interpolated Kneser-Ney
  .closed_form_discounts(n) -> D[n,3]                Chen-Goodman start values
  .dev_ce_and_grad(n, D, dev_counts) -> (bits per dev word token, grad[n,3])
  .tune_kn(n, dev_counts, maxfun=150) -> dict(D, D_init, ce_dev, ce_dev_init, nfev,
                                             converged, n_at_bounds, flag)
  .ml_logprobs(n), .ml_check(n, dev_counts)          unsmoothed model and its check
  .S(n)                                              stored n-grams with train count > 0
  .compressed_bytes(n, pieces)                       lzma size of pieces + count tables

Layout: every word is <s> (id V) followed by its symbols; events are the positions after <s>.
Probabilities are computed once per distinct k-gram (bottom-up through suffixes), and an
event of index i reads the value of its gram at level min(n, i+1).
"""
from __future__ import annotations

import lzma
from itertools import chain

import numpy as np
from scipy.optimize import minimize

LN2 = np.log(2.0)
BOUNDS = ((1e-6, 1.0), (1e-6, 2.0), (1e-6, 3.0))
FALLBACK = (0.5, 1.0, 1.5)


class NGram:
    def __init__(self, seqs, V: int, train_counts, K: int) -> None:
        self.V, self.K = int(V), int(K)
        W = self.n_words = len(seqs)
        self.train_counts = np.asarray(train_counts, dtype=np.int64)
        lens = np.fromiter(map(len, seqs), dtype=np.int64, count=W)
        self.lens = lens
        total = int(lens.sum()) + W
        starts = np.zeros(W, dtype=np.int64)
        np.cumsum(lens[:-1] + 1, out=starts[1:])
        x = np.full(total, self.V, dtype=np.int64)
        is_event = np.ones(total, dtype=bool)
        is_event[starts] = False
        x[is_event] = np.fromiter(chain.from_iterable(seqs), dtype=np.int64, count=total - W)
        word = np.repeat(np.arange(W, dtype=np.int32), lens + 1)
        i = np.arange(total, dtype=np.int64) - np.repeat(starts, lens + 1)

        self.ev_pos = np.flatnonzero(is_event)
        self.ev_i = i[self.ev_pos].astype(np.int32)
        self.ev_word = word[self.ev_pos]
        weight = self.train_counts[word].astype(np.float64)

        # per level k (index k; index 0 unused): position -> gram id, and per-gram arrays
        self.g = [None] * (K + 1)
        self.ctx = [None] * (K + 1)
        self.suf = [None] * (K + 1)
        self.last = [None] * (K + 1)
        self.raw = [None] * (K + 1)
        self.n_ctx = [0] * (K + 1)
        starts_bos = [None] * (K + 1)
        g_prev = None
        for k in range(1, K + 1):
            valid = np.flatnonzero(i >= max(k - 1, 1))
            g = np.full(total, -1, dtype=np.int64)
            if k == 1:
                g[:] = x
                G = self.V + 1
                self.ctx[k] = np.zeros(G, dtype=np.int64)
                self.suf[k] = np.zeros(G, dtype=np.int64)
                self.last[k] = np.arange(G, dtype=np.int64)
                self.n_ctx[k] = 1
            else:
                key = g_prev[valid - 1] * (self.V + 1) + x[valid]
                uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
                G = len(uniq)
                g[valid] = inv
                occ = valid[first]  # one occurrence of each gram
                self.ctx[k] = g_prev[occ - 1]
                self.suf[k] = g_prev[occ]
                self.last[k] = x[occ]
                self.n_ctx[k] = len(self.last[k - 1])
            self.raw[k] = np.bincount(g[valid], weights=weight[valid], minlength=G)
            sb = np.zeros(G, dtype=bool)
            sb[g[(i == k - 1) & (g >= 0)]] = True
            starts_bos[k] = sb
            self.g[k] = g.astype(np.int32)
            g_prev = g

        self.cont = [None] * (K + 1)
        for k in range(1, K):
            G = len(self.raw[k])
            cc = np.bincount(self.suf[k + 1][self.raw[k + 1] > 0], minlength=G).astype(np.float64)
            self.cont[k] = np.where(starts_bos[k], self.raw[k], cc)
        self._cache: dict = {}

    # ---------- tables ----------
    def _table(self, k: int, top: bool) -> np.ndarray:
        return self.raw[k] if top else self.cont[k]

    def _stats(self, k: int, top: bool) -> tuple:
        """Per context: c(h), N1, N2, N3+."""
        key = (k, bool(top))
        if key not in self._cache:
            t, h, m = self._table(k, top), self.ctx[k], self.n_ctx[k]
            self._cache[key] = (
                np.bincount(h, weights=t, minlength=m),
                np.bincount(h[t == 1], minlength=m).astype(np.float64),
                np.bincount(h[t == 2], minlength=m).astype(np.float64),
                np.bincount(h[t >= 3], minlength=m).astype(np.float64),
            )
        return self._cache[key]

    def _check_order(self, n: int) -> None:
        if not 1 <= n <= self.K:
            raise ValueError(f"order {n} outside 1..{self.K}")

    def _word_logprobs(self, n: int, P: list) -> np.ndarray:
        """P[m] = per-gram probabilities used by events of level m."""
        lp = np.empty(len(self.ev_pos))
        level = np.minimum(self.ev_i + 1, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            for m in range(1, n + 1):
                sel = level == m
                lp[sel] = np.log2(P[m][self.g[m][self.ev_pos[sel]]])
        return np.bincount(self.ev_word, weights=lp, minlength=self.n_words)

    # ---------- Witten-Bell ----------
    def wb_logprobs(self, orders: list[int]) -> dict[int, np.ndarray]:
        top = max(orders)
        self._check_order(top)
        P: list = [None] * (top + 1)
        prev = np.array([1.0 / self.V])
        for k in range(1, top + 1):
            h = self.ctx[k]
            c, N1, N2, N3 = self._stats(k, True)
            c, T = c[h], (N1 + N2 + N3)[h]
            pp = prev[self.suf[k]]
            den = c + T
            P[k] = np.where(den > 0, (self.raw[k] + T * pp) / np.where(den > 0, den, 1.0), pp)
            prev = P[k]
        return {n: self._word_logprobs(n, P) for n in orders}

    # ---------- Kneser-Ney ----------
    def kn_logprobs(self, n: int, D: np.ndarray) -> np.ndarray:
        self._check_order(n)
        D = np.asarray(D, dtype=np.float64).reshape(n, 3)
        P: list = [None] * (n + 1)
        prev = np.array([1.0 / self.V])
        for k in range(1, n + 1):
            # events of level k < n start with <s>, where continuation and raw tables agree
            top = k == n
            t, h = self._table(k, top), self.ctx[k]
            c, N1, N2, N3 = self._stats(k, top)
            d = D[k - 1]
            cg = c[h]
            safe = np.where(cg > 0, cg, 1.0)
            disc = np.concatenate(([0.0], d))[np.minimum(t, 3).astype(np.int64)]
            pp = prev[self.suf[k]]
            gamma = (d[0] * N1 + d[1] * N2 + d[2] * N3)[h]
            P[k] = np.where(cg > 0, (t - disc) / safe + gamma / safe * pp, pp)
            prev = P[k]
        return self._word_logprobs(n, P)

    def closed_form_discounts(self, n: int) -> np.ndarray:
        self._check_order(n)
        D = np.empty((n, 3))
        for k in range(1, n + 1):
            t = self._table(k, k == n)
            n1, n2, n3, n4 = (float(np.count_nonzero(t == j)) for j in (1, 2, 3, 4))
            d = list(FALLBACK)
            if n1 > 0 and n2 > 0:
                Y = n1 / (n1 + 2 * n2)
                d[0] = 1 - 2 * Y * n2 / n1
                if n3 > 0:
                    d[1] = 2 - 3 * Y * n3 / n2
                    if n4 > 0:
                        d[2] = 3 - 4 * Y * n4 / n3
            D[k - 1] = [np.clip(v, lo, hi) for v, (lo, hi) in zip(d, BOUNDS)]
        return D

    def _dev_problem(self, n: int, dev_counts: np.ndarray) -> list:
        """Compact arrays restricted to the grams that dev events depend on.

        Events sharing their highest gram (level m, gram) are merged into one weight.
        """
        self._check_order(n)
        w = np.asarray(dev_counts, dtype=np.float64)
        ew = w[self.ev_word]
        level = np.minimum(self.ev_i + 1, n)
        weights = [None] * (n + 1)
        for m in range(1, n + 1):
            sel = (level == m) & (ew > 0)
            weights[m] = np.bincount(self.g[m][self.ev_pos[sel]], weights=ew[sel],
                                     minlength=len(self.raw[m]))
        ids = [None] * (n + 1)
        need = weights[n] > 0
        for k in range(n, 0, -1):
            ids[k] = np.flatnonzero(need)
            if k > 1:
                need = weights[k - 1] > 0
                need[self.suf[k][ids[k]]] = True
        total = w.sum()
        levels = []
        for k in range(1, n + 1):
            j = ids[k]
            top = k == n
            h = self.ctx[k][j]
            c, N1, N2, N3 = self._stats(k, top)
            t = self._table(k, top)[j]
            c = c[h]
            has = c > 0
            inv_c = np.where(has, 1.0 / np.where(has, c, 1.0), 0.0)
            if k == 1:
                suf = np.zeros(len(j), dtype=np.int64)
            else:
                suf = np.searchsorted(ids[k - 1], self.suf[k][j])
            levels.append(dict(
                base=t * inv_c, cls=np.minimum(t, 3).astype(np.int8), inv_c=inv_c, has=has,
                r=np.stack([N1[h] * inv_c, N2[h] * inv_c, N3[h] * inv_c]),  # N_j / c(h)
                suf=suf, w=weights[k][j] / total))
        return levels

    def _dev_eval(self, levels: list, D: np.ndarray) -> tuple[float, np.ndarray]:
        n = len(levels)
        prev = np.array([1.0 / self.V])
        fwd = []
        ce = 0.0
        for k, L in enumerate(levels):
            d = D[k]
            dv = np.array([0.0, d[0], d[1], d[2]])[L["cls"]]
            gamma = d[0] * L["r"][0] + d[1] * L["r"][1] + d[2] * L["r"][2]
            gamma = np.where(L["has"], gamma, 1.0)
            pp = prev[L["suf"]]
            P = L["base"] - dv * L["inv_c"] + gamma * pp
            used = L["w"] > 0
            ce -= np.dot(L["w"][used], np.log2(P[used]))
            fwd.append((P, pp, gamma))
            prev = P
        grad = np.zeros((n, 3))
        adj = np.zeros(len(levels[-1]["w"]))
        for k in range(n - 1, -1, -1):
            L = levels[k]
            P, pp, gamma = fwd[k]
            used = L["w"] > 0
            adj[used] -= L["w"][used] / (P[used] * LN2)
            a_pp = adj * pp
            a_c = np.bincount(L["cls"], weights=adj * L["inv_c"], minlength=4)
            for j in range(3):
                grad[k, j] = np.dot(a_pp, L["r"][j]) - a_c[j + 1]
            if k > 0:
                adj = np.bincount(L["suf"], weights=adj * gamma, minlength=len(levels[k - 1]["w"]))
        return float(ce), grad

    def dev_ce_and_grad(self, n: int, D: np.ndarray, dev_counts) -> tuple[float, np.ndarray]:
        D = np.asarray(D, dtype=np.float64).reshape(n, 3)
        return self._dev_eval(self._dev_problem(n, dev_counts), D)

    def tune_kn(self, n: int, dev_counts, maxfun: int = 150) -> dict:
        levels = self._dev_problem(n, dev_counts)
        bounds = list(BOUNDS) * n
        D_init = self.closed_form_discounts(n)

        def fun(v: np.ndarray) -> tuple[float, np.ndarray]:
            ce, grad = self._dev_eval(levels, v.reshape(n, 3))
            return ce, grad.ravel()

        ce_init = fun(D_init.ravel())[0]
        nfev = 1

        def attempt(x0: np.ndarray, start_ce: float):
            res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxfun": maxfun})
            msg = res.message.decode() if isinstance(res.message, bytes) else str(res.message)
            failed = (not np.isfinite(res.fun)) or "ABNORMAL" in msg or res.fun > start_ce + 1e-12
            return res, failed

        res, failed = attempt(D_init.ravel(), ce_init)
        nfev += res.nfev
        flag = ""
        if failed:
            flag = "restart"
            x0 = np.tile(FALLBACK, n)
            start_ce = fun(x0)[0]
            res, failed = attempt(x0, start_ce)
            nfev += res.nfev + 1
            if failed:
                flag = "powell"
                res = minimize(lambda v: fun(v)[0], x0, method="Powell", bounds=bounds,
                               options={"maxfev": 4000, "xtol": 1e-6, "ftol": 1e-10})
                nfev += res.nfev
        D = np.asarray(res.x, dtype=np.float64).reshape(n, 3)
        lo = np.array([b[0] for b in BOUNDS])
        hi = np.array([b[1] for b in BOUNDS])
        return dict(D=D, D_init=D_init, ce_dev=float(res.fun), ce_dev_init=float(ce_init),
                    nfev=int(nfev), converged=bool(res.success),
                    n_at_bounds=int(np.sum((D <= lo + 1e-9) | (D >= hi - 1e-9))), flag=flag)

    # ---------- unsmoothed ----------
    def ml_logprobs(self, n: int) -> np.ndarray:
        self._check_order(n)
        P: list = [None] * (n + 1)
        for m in range(1, n + 1):
            c = self._stats(m, True)[0][self.ctx[m]]
            with np.errstate(divide="ignore", invalid="ignore"):
                P[m] = self.raw[m] / c
        return self._word_logprobs(n, P)

    def ml_check(self, n: int, dev_counts) -> float:
        sel = (np.asarray(dev_counts) > 0) & (self.train_counts > 0) & (self.lens <= n - 1)
        if not sel.any():
            return 0.0
        ref = np.log2(self.train_counts[sel] / self.train_counts.sum())
        err = np.abs(self.ml_logprobs(n)[sel] - ref)
        return float(np.max(np.where(np.isfinite(err), err, np.inf)))

    # ---------- size ----------
    def S(self, n: int) -> int:
        self._check_order(n)
        return int(sum(np.count_nonzero(self.raw[k] > 0) for k in range(1, n + 1)))

    def compressed_bytes(self, n: int, pieces: list[str]) -> int:
        self._check_order(n)
        if self.V >= 65536:
            raise ValueError("symbol ids do not fit uint16")
        parts = ["\n".join(pieces).encode("utf-8")]
        sym = None  # symbols of every k-gram; gram ids are already in lexicographic order
        for k in range(1, n + 1):
            last = self.last[k].astype(np.uint16)[:, None]
            sym = last if k == 1 else np.concatenate([sym[self.ctx[k]], last], axis=1)
            keep = self.raw[k] > 0
            rec = np.empty(int(keep.sum()), dtype=[("g", "<u2", (k,)), ("c", "<u4")])
            rec["g"] = sym[keep]
            rec["c"] = self.raw[k][keep]
            parts.append(rec.tobytes())
        return len(lzma.compress(b"".join(parts), preset=6))
