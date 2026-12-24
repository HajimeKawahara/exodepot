"""Minimum collisional heating in steady cross-field flow."""

import numpy as np


def floor(ion_neutral, electron_neutral, ion_electron, magnetic):
    """Return coefficients multiplying squared neutral and ion speeds separately.

    All arguments broadcast and have units of mass per volume per time.
    The last argument is charge density of one sign times signed field
    (divide by the speed of light in Gaussian units).
    """
    a, d, c, b = np.broadcast_arrays(*[
        np.asarray(v, float) for v in
        (ion_neutral, electron_neutral, ion_electron, magnetic)
    ])
    if (not all(np.isfinite(v).all() for v in (a, d, c, b))
            or np.any(a <= 0) or np.any(d <= 0) or np.any(c < 0)):
        raise ValueError("Need finite inputs, positive neutral drags and nonnegative mutual drag")
    scale = np.maximum(np.maximum(a, d), np.maximum(c, abs(b)))
    a, d, c, b = (v / scale for v in (a, d, c, b))
    det = a*d + (a+d)*c
    field = b*b
    with np.errstate(divide="raise", invalid="raise"):
        common = (a+d)*field*(det+field)
        neutral = common / ((det+field)**2 + field*(d-a)**2)
        ion = common / (det**2 + field*(a+d)*(a+c))
    return scale*neutral, scale*ion
