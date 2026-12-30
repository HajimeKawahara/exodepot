"""Velocity and convective acceleration inside a steady meridional cell."""
from typing import NamedTuple

import numpy as np

from methods.shaped_overturning.projection import radial_factor


class Motion(NamedTuple):
    radial: np.ndarray
    polar: np.ndarray
    radial_acceleration: np.ndarray
    polar_acceleration: np.ndarray


def motion(radius, mu, speed, coefficient, weight, derivative, second):
    """Evaluate (v dot grad)v for a shaped spherical overturning cell.

    Supply the weight and its first two derivatives with respect to the
    cosine of colatitude. Use units of speed times radius squared for
    coefficient. Speed and coefficient must be constant inside the cell.
    """
    args = radius, mu, speed, coefficient, weight, derivative, second
    if any(np.iscomplexobj(a) for a in args):
        raise ValueError("Use real coordinates, speeds and weights.")
    arrays = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in args))
    r, m, u, c, h, dh, d2h = arrays
    if (not all(np.isfinite(a).all() for a in arrays)
            or np.any(r <= 0) or np.any(np.abs(m) > 1)):
        raise ValueError("Use finite inputs with r > 0 and |mu| <= 1.")
    s2 = (1. - m) * (1. + m)
    s = np.sqrt(s2)
    q = radial_factor(m, h, dh)
    dq = h + 2. * m * dh - 0.5 * s2 * d2h
    b = c / r / r
    vr = (b - u) * q
    vt = u * s * h
    ar = (-2. * b * vr * q - vt * (s * (b - u) * dq + vt)) / r
    at = vt * (u * (m * h - s2 * dh) + vr) / r
    result = Motion(vr, vt, ar, at)
    if not all(np.isfinite(a).all() for a in result):
        raise ArithmeticError("Rescale the cell coordinates and velocity.")
    return result
