"""Gaussian probability of a finite rectangle for many means with one covariance."""

from functools import lru_cache

import numpy as np
from scipy.special import log_ndtr, logsumexp, roots_legendre


@lru_cache(maxsize=8)
def _rule(order):
    x, w = roots_legendre(order)
    return (x + 1) / 2, np.log(w / 2)


def log_mass(mean, covariance, lower, upper, *, order=96, axis=0):
    """Return log P(lower < X < upper) for means of shape (..., 2).

    The covariance (2, 2) must be symmetric positive definite. Integrate
    coordinate axis numerically and condition the other coordinate on it.
    Compare orders and axes when the density or conditional CDF is steep.
    """
    m, c, a, b = (np.asarray(v, float) for v in (mean, covariance, lower, upper))
    if m.shape[-1:] != (2,) or c.shape != (2, 2) or a.shape != (2,) or b.shape != (2,):
        raise ValueError("expected two coordinates and one shared covariance")
    if not all(np.all(np.isfinite(v)) for v in (m, c, a, b)) or np.any(a >= b):
        raise ValueError("need finite inputs and strictly ordered bounds")
    if axis not in (0, 1) or not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("choose axis 0 or 1 and integer order >= 2")
    i, j = int(axis), 1 - int(axis)
    if not np.allclose(c, c.T, rtol=1e-12, atol=0):
        raise ValueError("asymmetric covariance")
    try:
        L = np.linalg.cholesky(c[np.ix_([i, j], [i, j])])
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance must be positive definite") from exc

    t, log_w = _rule(order)
    width = b[i] - a[i]
    z = ((a[i] - m[..., i, None]) + width * t) / L[0, 0]
    marginal = log_w + np.log(width / L[0, 0]) - (np.log(2 * np.pi) + z**2) / 2
    shift = L[1, 0] * z
    lo = (a[j] - m[..., j, None] - shift) / L[1, 1]
    hi = (b[j] - m[..., j, None] - shift) / L[1, 1]

    # Nearly equal CDFs lose the interval width. Integrate the density
    # directly when it changes little across the conditional interval.
    w = (b[j] - a[j]) / L[1, 1]
    thin = w <= .1 / (1 + np.abs(lo))
    conditional = np.empty_like(lo)
    if np.any(thin):
        t, log_w = _rule(4)
        x = lo[thin, None] + w * t
        conditional[thin] = (np.log(w) - np.log(2 * np.pi) / 2
                             + logsumexp(log_w - x**2 / 2, axis=-1))

    # Reflect positive intervals to keep both CDFs away from saturation.
    lo, hi = lo[~thin], hi[~thin]
    top = log_ndtr(np.where(lo > 0, -lo, hi))
    bottom = log_ndtr(np.where(lo > 0, -hi, lo))
    conditional[~thin] = top + np.log(-np.expm1(bottom - top))
    value = logsumexp(marginal + conditional, axis=-1)
    if np.any(~np.isfinite(value)) or np.any(value > 1e-8):
        raise ArithmeticError("unresolved probability, check scaling and quadrature")
    return np.minimum(value, 0.0)
