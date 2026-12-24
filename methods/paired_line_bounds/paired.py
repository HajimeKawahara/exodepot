"""Sharp support of two pure absorption lines with a shared optical depth."""

import numpy as np


def paired_support(a, b, tau_max, q_min, q_max=None):
    """Return the maximum signed loss in each independent cell.

    Maximize a*(1-exp(-t)) + b*(1-exp(-q*t)) for 0 <= t <= tau_max
    and q_min <= q <= q_max <= 1. The weights broadcast. The bounds
    are scalars. Omit q_max for a fixed optical depth ratio.
    """
    upper = q_min if q_max is None else q_max
    bounds = np.asarray([tau_max, q_min, upper], float)
    if bounds.shape != (3,) or not np.all(np.isfinite(bounds)):
        raise ValueError("Expected finite scalar bounds")
    t, lo, hi = bounds
    if t < 0 or not 0 <= lo <= hi <= 1:
        raise ValueError("Expected tau_max >= 0 and 0 <= q_min <= q_max <= 1")
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Expected finite weights")

    # Select the ratio by monotonicity, then check both depth endpoints.
    loss = np.where(b >= 0, -np.expm1(-hi * t), -np.expm1(-lo * t))
    best = np.maximum(0.0, b * loss - a * np.expm1(-t))

    # Only positive a and negative b can give an interior maximum.
    if 0 < lo < 1 and t > 0:
        mask = (a > 0) & (b < 0)
        x, y = a[mask], b[mask]
        depth = (np.log(x) - np.log(-y) - np.log(lo)) / (1 - lo)
        depth = np.clip(depth, 0.0, t)
        value = -x * np.expm1(-depth) - y * np.expm1(-lo * depth)
        best = np.asarray(best)
        best[mask] = np.maximum(best[mask], value)
    return best


def log_loss_weights(weights, loss_max):
    """Linear upper weights for a signed sum of -log(1-loss).

    Use on detector pixels before pulling the weights back to the cells.
    Each fractional loss must lie between zero and its supplied cap.
    """
    w, m = np.broadcast_arrays(np.asarray(weights, float), np.asarray(loss_max, float))
    if not np.all(np.isfinite(w)) or not np.all((0 <= m) & (m < 1)):
        raise ValueError("Expected finite weights and 0 <= loss_max < 1")
    secant = np.divide(-np.log1p(-m), m, out=np.ones_like(m), where=m > 0)
    return np.where(w > 0, w * secant, w)
