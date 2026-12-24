"""Project one sampled spectrum onto the order imposed by bounded line centers."""

from numbers import Integral

import numpy as np
from scipy.optimize import isotonic_regression

from methods.ordered_profiles.order import ordered_profile


def _cover(y, m):
    """Least ordered majorant of a bounded vector."""
    n = y.size // 2
    j = np.arange(-n, n + 1)
    z = y.copy()
    for a, b in ((y, z), (y[::-1], z[::-1])):
        k = n + np.minimum(j, -2 * m - j)
        i = k >= 0
        b[i] = np.maximum(b[i], np.maximum.accumulate(a)[k[i]])
    return z


def _normalized_weights(weights, shape):
    if np.iscomplexobj(weights):
        raise ValueError("Expected real weights")
    w = np.broadcast_to(np.asarray(weights, float), shape)
    if not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("Expected positive finite weights")
    scale = w.max()
    w = w / scale
    if (w == 0).any():
        raise ValueError("Weight ratios exceed the floating point range")
    return w, scale


def ordered_projection(data, radius, peak=1.0, sweeps=50, *, weights=1.0):
    """Return a feasible profile and a bound on its weighted L2 projection error.

    Use a finite real vector on an odd grid. Radius is a nonnegative integer
    in grid cells. Peak is a common upper bound in the same units as data.
    Supply a positive scalar or one positive least-squares weight per sample.
    Increase sweeps if the error estimate is too large. The bound excludes roundoff.
    """
    if np.ndim(data) != 1 or np.iscomplexobj(data):
        raise ValueError("Expected one real spectrum")
    if np.ndim(peak) or np.iscomplexobj(peak) or not np.isfinite(peak) or peak <= 0:
        raise ValueError("Expected a positive finite peak")
    if not isinstance(sweeps, Integral) or isinstance(sweeps, bool) or sweeps < 1:
        raise ValueError("Expected a positive integer sweep count")
    x = np.asarray(data, dtype=float)
    ordered_profile(x, radius)  # Validate the grid and radius with the shared oracle.
    # A common factor changes the norm but leaves the minimizer unchanged.
    w, weight_scale = _normalized_weights(weights, x.shape)
    scale = max(np.finfo(float).tiny, np.abs(x).max())
    x = x / scale
    cap = min(float(peak), scale) / scale  # Clipping above max(data) preserves order.
    n = x.size // 2
    m = min(n, int(radius))
    p = n - m
    y = x.copy()
    if m == 0:
        # Pool mirror pairs by weight, counting the central sample once.
        pairs = w[:n] + w[:n:-1]
        mean = (w[:n] * x[:n] + w[:n:-1] * x[:n:-1]) / pairs
        a = isotonic_regression(np.r_[mean, x[n]], weights=np.r_[pairs, w[n]]).x
        y = np.r_[a, a[:-1][::-1]]
    elif p:
        # Dykstra corrections for two monotone tails with box constraints,
        # then disjoint pairs obtained by reflection about each endpoint.
        tail, left, right = np.zeros((3, x.size))
        mirror = slice(2 * p, p, -1)
        for _ in range(sweeps):
            y += tail
            tail[:] = y
            for a, c in ((y, w), (y[::-1], w[::-1])):
                a[:p + 1] = isotonic_regression(a[:p + 1], weights=c[:p + 1]).x
            np.clip(y, 0, cap, out=y)
            tail -= y
            for a, c, correction in ((y, w, left), (y[::-1], w[::-1], right)):
                a += correction
                d = np.maximum(0, a[:p] - a[mirror])
                total = c[:p] + c[mirror]
                correction[:p] = d * (c[mirror] / total)
                correction[mirror] = -d * (c[:p] / total)
                a -= correction

    z = _cover(np.clip(y, 0, cap), m)
    residual = w * (x - z)
    _, mask = ordered_profile(residual, m)
    gap = residual @ (cap * mask - z)
    error = np.sqrt(max(0.0, gap)) * np.sqrt(weight_scale)
    return np.minimum(peak, scale * z), scale * error
