"""Optimize a common shift with a bounded amplitude for each independent line."""
import numpy as np
from numpy.polynomial import Polynomial


def _roots(poly):
    return [r.real for r in poly.roots() if abs(r.imag) < 1e-7 and -1 < r.real < 1]


def _quadratic(row):
    left, mid, right = row
    return Polynomial([mid, (right - left) / 2, (right + left) / 2 - mid])


def profiled_shift(grid, cross, norm2, bounds=(0., 3.)):
    """Maximize sum(2*a*cross - a**2*norm2) over shift and line scales a.

    Arrays have shape (lines, samples). The odd grid alternates knots and
    midpoints. Each pair of intervals defines one quadratic interpolant
    of each score term. Return shift, fitted amplitudes and gain.
    """
    if any(np.iscomplexobj(x) for x in (grid, cross, norm2, bounds)):
        raise ValueError("Real statistics required")
    x, p, n, limits = (np.asarray(x, float) for x in (grid, cross, norm2, bounds))
    if x.ndim != 1 or x.size < 3 or x.size % 2 == 0 or (np.diff(x) <= 0).any():
        raise ValueError("Need an increasing odd grid with at least three points")
    if p.ndim != 2 or n.shape != p.shape or not p.size or p.shape[1] != x.size:
        raise ValueError("Expected matching line by sample arrays")
    if limits.shape != (2,) or limits[0] > limits[1]:
        raise ValueError("Check amplitude limits")
    if any(not np.isfinite(t).all() for t in (x, p, n, limits)):
        raise ValueError("All inputs must be finite")
    gaps = np.diff(x)
    if not np.allclose(gaps[::2], gaps[1::2], rtol=1e-9, atol=0):
        raise ValueError("Every interior odd index must be a midpoint")
    best = -np.inf
    for j in range(0, x.size - 2, 2):
        terms = [(_quadratic(u), _quadratic(v))
                 for u, v in zip(p[:, j:j+3], n[:, j:j+3])]
        cuts = {-1., 1.}
        for u, v in terms:
            if min(v(t) for t in [-1., 1., *_roots(v.deriv())]) <= 0:
                raise ValueError("Squared norms must stay positive between samples")
            for bound in limits:
                cuts.update(_roots(u - bound*v))
        points = sorted(cuts)
        for lo, hi in zip(points, points[1:]):
            mid = (lo + hi) / 2
            slope, denom = Polynomial([0.]), Polynomial([1.])
            for u, v in terms:
                a = u(mid) / v(mid)
                if limits[0] < a < limits[1]:
                    # Derivative of u**2/v inside the amplitude bounds.
                    slope = slope*v*v + denom*u*(2*u.deriv()*v - u*v.deriv())
                    denom = denom*v*v
                else:
                    b = np.clip(a, *limits)
                    slope += denom*(2*b*u - b*b*v).deriv()
            cuts.update(t for t in _roots(slope) if lo < t < hi)
        for t in sorted(cuts):
            c, d = np.array([(u(t), v(t)) for u, v in terms]).T
            a = np.clip(c/d, *limits)
            gain = np.sum(a*(2*c - a*d))
            if gain > best:
                best = gain
                result = x[j+1] + t*gaps[j], a, gain
    return result
