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


def ordered_projection(data, radius, peak=1.0, sweeps=50):
    """Return a feasible profile and an upper bound on its L2 projection error.

    Use a finite real vector on an odd grid. Radius is a nonnegative integer
    in grid cells. Peak is a common upper bound in the same units as data.
    Increase sweeps if the error estimate is too large. Floating point roundoff
    is excluded from the estimate.
    """
    if np.ndim(data) != 1 or np.iscomplexobj(data):
        raise ValueError("Expected one real spectrum")
    if np.ndim(peak) or np.iscomplexobj(peak) or not np.isfinite(peak) or peak <= 0:
        raise ValueError("Expected a positive finite peak")
    if not isinstance(sweeps, Integral) or isinstance(sweeps, bool) or sweeps < 1:
        raise ValueError("Expected a positive integer sweep count")
    x = np.asarray(data, dtype=float)
    ordered_profile(x, radius)  # Validate the grid and radius with the shared oracle.
    scale = max(np.finfo(float).tiny, np.abs(x).max())
    x = x / scale
    cap = min(float(peak), scale) / scale  # Clipping above max(data) preserves order.
    n = x.size // 2
    m = min(n, int(radius))
    p = n - m
    y = x.copy()
    if m == 0:
        # Tied mirror samples. The central sample has multiplicity one.
        w = np.full(n + 1, 2.0)
        w[-1] = 1.0
        a = isotonic_regression((x[:n + 1] + x[::-1][:n + 1]) / 2, weights=w).x
        y = np.r_[a, a[:-1][::-1]]
    elif p:
        # Dykstra corrections for two monotone tails with box constraints,
        # then disjoint pairs obtained by reflection about each endpoint.
        tail, left, right = np.zeros((3, x.size))
        for _ in range(sweeps):
            y += tail
            tail[:] = y
            for a in (y, y[::-1]):
                a[:p + 1] = isotonic_regression(a[:p + 1]).x
            np.clip(y, 0, cap, out=y)
            tail -= y
            for a, correction in ((y, left), (y[::-1], right)):
                a += correction
                d = np.maximum(0, (a[:p] - a[2 * p:p:-1]) / 2)
                correction[:p], correction[2 * p:p:-1] = d, -d
                a -= correction

    z = _cover(np.clip(y, 0, cap), m)
    _, mask = ordered_profile(x - z, m)
    gap = (x - z) @ (cap * mask - z)
    return np.minimum(peak, scale * z), scale * np.sqrt(max(0.0, gap))
