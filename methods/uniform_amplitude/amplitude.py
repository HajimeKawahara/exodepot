"""Log likelihood ratio averaged over one uniformly distributed amplitude."""

import numpy as np
from scipy.special import erf, erfcx, exprel, roots_legendre


def log_average(score, norm2, lower=0., upper=1.):
    """Average exp(a*score - a**2*norm2/2) on [lower, upper] and take its log.

    Inputs broadcast together. The data and template may already have been
    whitened or projected. The noise law must be independent of amplitude.
    """
    b, q, lo, hi = np.broadcast_arrays(*(
        np.asarray(x, dtype=float) for x in (score, norm2, lower, upper)))
    if not all(np.isfinite(x).all() for x in (b, q, lo, hi)):
        raise ValueError("inputs must be finite")
    if np.any(q < 0) or np.any(lo >= hi):
        raise ValueError("require nonnegative norm2 and a positive interval")

    # Split at an interior maximum. Otherwise integrate away from the
    # nearest endpoint without subtracting two log probabilities in a tail.
    left, right = q * lo - b, b - q * hi
    width = hi - lo
    h = width * np.sqrt(q)
    middle = (left < 0) & (right < 0)
    peak = np.where(right > 0, hi, lo)
    peak[middle] = b[middle] / q[middle]
    integral = np.empty(b.shape)
    root = np.sqrt(2. * q[middle])
    integral[middle] = (np.sqrt(np.pi / 2.) / h[middle]
                        * (erf(-left[middle] / root) + erf(-right[middle] / root)))

    u = np.maximum(left, right) * width
    flat = ~middle & (h <= 1.e-8 * np.maximum(1., u))
    integral[flat] = exprel(-u[flat])
    small = ~middle & ~flat & (h + u < .02)
    if np.any(small):
        x, w = roots_legendre(4)
        t = .5 * (1. + x)
        integral[small] = np.exp(-u[small, None] * t - .5 * (h[small, None] * t)**2) @ (.5 * w)
    tail = ~middle & ~small & ~flat
    r = h[tail] / np.sqrt(2.)
    z = u[tail] / (2. * r)
    integral[tail] = (np.sqrt(np.pi / 2.) / h[tail]
                      * (erfcx(z) - np.exp(-u[tail] - r**2) * erfcx(z + r)))
    return peak * (b - .5 * peak * q) + np.log(integral)
