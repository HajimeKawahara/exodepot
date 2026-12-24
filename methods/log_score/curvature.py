"""Upper supports for a weighted least squares score after log1p."""

import numpy as np
from scipy.linalg import eigh


def _real(*values):
    if any(np.iscomplexobj(x) for x in values):
        raise ValueError("Expected real inputs.")
    a = [np.asarray(x, float) for x in values]
    if not all(x.size and np.isfinite(x).all() for x in a):
        raise ValueError("Expected nonempty finite inputs.")
    return a


def coefficients(residual, diagonal, lower, upper, fraction=.5):
    """Return the per-channel term of a quadratic upper bound.

    residual is Q times the data minus prediction residual in log space.
    Require 0 <= Q <= diag(diagonal) in the semidefinite order. The bounds
    cover every input to log1p, including the point of tangency. Subtract
    fraction times the *linear* normal matrix after pulling this diagonal
    term back into parameter space. See the README for the full formula.
    """
    *a, t = _real(residual, diagonal, lower, upper, fraction)
    e, p, lo, hi = np.broadcast_arrays(*a)
    if t.ndim or not 0. <= t < 1.:
        raise ValueError("Expected a scalar fraction in [0, 1).")
    if np.any(p < 0.) or np.any(lo <= -1.) or np.any(lo > hi):
        raise ValueError("Invalid precision ceiling or log1p interval.")
    curvature = -e / (1. + np.where(e >= 0., hi, lo))**2
    slope = np.maximum(np.abs(lo / (1. + lo)), np.abs(hi / (1. + hi)))
    return curvature + t / (1. - t) * p * slope**2


def box_upper(matrix, lower, upper):
    """Upper bound on x.T @ matrix @ x for componentwise displacement bounds.

    The box must contain the zero displacement. Roundoff is excluded.
    """
    h, a, b = _real(matrix, lower, upper)
    if a.ndim != 1 or b.shape != a.shape or h.shape != (len(a), len(a)):
        raise ValueError("Expected a square matrix and two matching vectors.")
    if np.any(a > 0.) or np.any(b < 0.):
        raise ValueError("The box must contain zero.")
    center, half = (a+b)*.5, (b-a)*.5
    # Scaling before taking the positive part can matter in narrow wings.
    def cost(scale):
        val, vec = eigh(.5*(h+h.T)*scale[:, None]*scale)
        keep = val > 0.
        rows = vec[:, keep].T / scale
        limit = np.abs(rows @ center) + np.abs(rows) @ half
        return float(val[keep] @ (limit**2))

    mag = np.maximum(-a, b)
    if not mag.any():
        return 0.
    return min(cost(np.ones_like(mag)), cost(np.maximum(mag/mag.max(), 1.e-8)))
