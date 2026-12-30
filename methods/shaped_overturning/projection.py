"""Ray projection of a separable, mass-conserving meridional flow."""
import numpy as np


def radial_factor(mu, weight, derivative):
    """Multiplier of the radial speed for angular weight h(mu) and h'(mu)."""
    return mu * weight - 0.5 * (1 - mu**2) * derivative


def project(impact, start, stop, intercept, cosine, shape, *, order=8):
    """Return segment-mean coefficients multiplying Flow.speed and Flow.coefficient.

    Along the ray, r^2 = impact^2 + t^2 and mu = (intercept + t*cosine)/r.
    The observer lies towards increasing t. Positive shifts are receding.
    The callable shape(mu) returns h(mu) and dh/dmu for NumPy arrays.
    """
    args = impact, start, stop, intercept, cosine
    if any(np.iscomplexobj(a) for a in args):
        raise ValueError("Supply real ray geometry.")
    b, lo, hi, k, d = np.broadcast_arrays(*(np.asarray(a, float) for a in args))
    if (not all(np.isfinite(x).all() for x in (b, lo, hi, k, d))
            or np.any((hi < lo) | (b < 0) | (abs(d) > 1))
            or np.any((b == 0) & (lo <= 0) & (hi >= 0))
            or np.any(abs(k) > b * (np.sqrt(1 - d*d) + 1e-12))):
        raise ValueError("Invalid segment or inconsistent axis projections.")
    points, weights = np.polynomial.legendre.leggauss(order)
    u = c = 0.
    for x, w in zip(points, weights):
        t = lo + 0.5 * (1 + x) * (hi - lo)
        r = np.hypot(b, t)
        mu = np.clip((k + t * d) / r, -1., 1.)
        h, dh = shape(mu)
        q = radial_factor(mu, h, dh)
        u = u + 0.5 * w * (h * d + (q - mu * h) * t / r)
        c = c - 0.5 * w * q * (t / r) / r**2
    if not (np.isfinite(u).all() and np.isfinite(c).all()):
        raise ArithmeticError("Check the weight and ray scale.")
    return u, c
