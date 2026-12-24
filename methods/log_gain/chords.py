"""Bound a signed weighted gain in log spectra with a shared grey continuum."""

import numpy as np


def gain_chords(weights, scale, peak, continuum_max):
    """Return two arrays bounding a change in a weighted logarithmic signal.

    Let 0 <= x <= peak and c in [0, continuum_max]. A linear interpolation
    between the returned arrays at the continuum fraction, times x,
    bounds weights * log(1 + scale * x / (1 + scale * c)) from above.
    Inputs broadcast. Only the continuum maximum must be scalar.
    """
    values = (weights, scale, peak, continuum_max)
    if any(np.iscomplexobj(x) for x in values):
        raise ValueError("Inputs must be real")
    w, b, d, cap = (np.asarray(x, dtype=float) for x in values)
    if (cap.ndim or not all(x.size and np.isfinite(x).all() for x in (w, b, d, cap))
            or b.min() < 0 or d.min() < 0 or cap < 0):
        raise ValueError("Need finite weights, nonnegative scale and peak, and a scalar continuum limit")
    with np.errstate(over="raise", invalid="raise"):
        a = 1. + b * d / 2.
        h = b * cap
        z = w * b
        # The chord of 1/(a + h*t) exceeds it by a relative amount
        # h^2 * t*(1-t) / (a*(a+h)). Correct its largest overshoot.
        correction = 1. - (h / (2. * a + h)) ** 2
        pos = np.maximum(z, 0.)
        neg = np.minimum(z, 0.) * correction
        return pos + neg / a, pos / (1. + h) + neg / (a + h)
