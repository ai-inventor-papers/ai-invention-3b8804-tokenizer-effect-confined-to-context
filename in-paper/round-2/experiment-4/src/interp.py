"""Matched-size interpolation in ln(stored n-grams) (plan section 8)."""
from __future__ import annotations

import math


def interpolate(points: dict[int, tuple[int, float, float]], B: float, grid: list[int]) -> dict | None:
    """Cross-entropy at B stored n-grams.

    `points` = {V: (S, ce_dev, ce_test)} of one condition, order and smoother; `grid` = its sorted
    V values. Only neighbouring grid values that both have points and bracket B are used. Among
    several such pairs the lowest interpolated DEV CE wins; the rest are listed under 'others'.
    Returns None if B is unattainable (never extrapolates).
    """
    found = []
    for v_lo, v_hi in zip(grid, grid[1:]):
        if v_lo not in points or v_hi not in points:
            continue
        s_lo, dev_lo, test_lo = points[v_lo]
        s_hi, dev_hi, test_hi = points[v_hi]
        if (s_lo - B) * (s_hi - B) > 0:
            continue
        a = 0.0 if s_lo == s_hi else (math.log(B) - math.log(s_lo)) / (math.log(s_hi) - math.log(s_lo))
        found.append(dict(V_lo=v_lo, V_hi=v_hi, a=a, S_lo=s_lo, S_hi=s_hi,
                          ce_dev=(1 - a) * dev_lo + a * dev_hi, ce_test=(1 - a) * test_lo + a * test_hi))
    if not found:
        return None
    best = min(found, key=lambda r: r['ce_dev'])
    return {**best, 'others': [r for r in found if r is not best]}
