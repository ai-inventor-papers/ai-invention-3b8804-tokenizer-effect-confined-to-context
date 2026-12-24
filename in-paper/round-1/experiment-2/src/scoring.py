"""Scoring of word log2-probabilities against target counts.

lp = log2 P of the words of an evaluation set, y = their target counts (> 0), f = y / sum(y).
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import spearmanr

LN2 = np.log(2.0)


def log2q(lp, a):
    """log2 of the distribution proportional to 2**(a*lp) over the evaluation set."""
    z = a * np.asarray(lp, dtype=np.float64) * LN2
    return (z - logsumexp(z)) / LN2


def ce(lp, y, a):
    """Cross-entropy (bits) of the target frequencies under log2q(lp, a)."""
    y = np.asarray(y, dtype=np.float64)
    return float(-np.dot(y / y.sum(), log2q(lp, a)))


def fit_exponent(lp, y):
    """Exponent minimising ce on [0, 5], or on [0, 10] if the minimiser is at the upper end."""
    for upper in (5.0, 10.0):
        res = minimize_scalar(lambda a: ce(lp, y, a), bounds=(0.0, upper), method='bounded',
                              options=dict(xatol=1e-7))
        a = float(res.x)
        if upper - a > 1e-3:
            break
    # the bounded method never evaluates the end points themselves
    return min((a, 0.0, upper), key=lambda v: ce(lp, y, v))


def entropy(y):
    y = np.asarray(y, dtype=np.float64)
    f = y / y.sum()
    f = f[f > 0]
    return float(-np.dot(f, np.log2(f)))


def spearman(u, v):
    """Spearman correlation; nan if fewer than 3 points or a constant input."""
    u, v = np.asarray(u), np.asarray(v)
    if len(u) < 3 or np.all(u == u[0]) or np.all(v == v[0]):
        return float('nan')
    return float(spearmanr(u, v).statistic)


def partial_spearman(u, v, z):
    """Spearman correlation of u and v with z partialled out; nan if undefined."""
    r_uv, r_uz, r_vz = spearman(u, v), spearman(u, z), spearman(v, z)
    denom = (1.0 - r_uz ** 2) * (1.0 - r_vz ** 2)
    if not (np.isfinite(r_uv) and np.isfinite(denom) and denom > 1e-12):
        return float('nan')
    return float((r_uv - r_uz * r_vz) / np.sqrt(denom))
