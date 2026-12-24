"""Concave support and marginal price under a total area or optical depth budget."""
import numpy as np


def allocation(gain, cost, budget, *, opacity=False):
    """Maximize sum(gain*f(x)) with x >= 0 and sum(cost*x) <= budget.

    The gain and cost inputs broadcast to a single allocation problem.
    Each entry in budget gives a different limit. Use f(x) = min(x, 1)
    by default or f(x) = 1-exp(-x) with opacity=True. Return maximum
    and a nonnegative marginal price in the shape of budget.
    """
    if any(np.iscomplexobj(x) for x in (gain, cost, budget)):
        raise ValueError("Use real inputs")
    g, c = np.broadcast_arrays(np.asarray(gain, float), np.asarray(cost, float))
    b = np.asarray(budget, float)
    if any(not np.isfinite(x).all() for x in (g, c, b)):
        raise ValueError("Use finite inputs")
    if (c <= 0).any() or (b < 0).any():
        raise ValueError("Need positive costs and nonnegative budgets")
    keep = g > 0
    if not keep.any():
        return np.zeros_like(b), np.zeros_like(b)
    g, c = g[keep], c[keep]
    ratio = g/c
    if not np.isfinite(ratio).all() or (ratio == 0).any():
        raise ValueError("Rescale costs and gains")
    order = np.argsort(ratio)[::-1]
    r = ratio[order]
    C, G = np.cumsum(c[order]), np.cumsum(g[order])
    if opacity:
        # At price p the positive depths are log(r/p) for r > p.
        logs = np.log(r) - np.log(r[0])
        L = np.cumsum(c[order]*logs)
        threshold = np.maximum.accumulate(L - C*logs)
        k = np.maximum(0, np.searchsorted(threshold, b, side="right") - 1)
        price = r[0]*np.exp((L[k] - b)/C[k])
        # While only the top efficiency is active, equal depths avoid
        # cancellation even when the price rounds to the initial slope.
        value = np.where(r[k] == r[0], -G[k]*np.expm1(-b/C[k]), G[k] - price*C[k])
    else:
        k = np.searchsorted(C, b, side="right")
        price = np.r_[r, 0.][k]
        value = np.r_[0., G][k] + price*(b - np.r_[0., C][k])
    return np.where(b == 0, 0., np.maximum(value, 0.)), price
