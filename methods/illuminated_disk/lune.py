"""Projected quadrature for the illuminated part of a spherical disk."""

from numbers import Real
from typing import NamedTuple

import numpy as np


class Disk(NamedTuple):
    normal: np.ndarray
    mu_in: np.ndarray
    mu_out: np.ndarray
    relative_azimuth: np.ndarray
    weight: np.ndarray


def illuminated_disk(alpha, order=16):
    """Return nodes for a parallel beam at phase angle alpha in radians.

    The observer lies on +z and the source in direction (sin(alpha), 0,
    cos(alpha)). Weights integrate intensity over projected area divided
    by pi for a unit sphere. Relative azimuth is unsigned in radians.
    """
    if not isinstance(alpha, Real) or not 0 <= alpha <= np.pi:
        raise ValueError("Expected a phase angle in [0, pi]")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Expected a positive quadrature order")
    alpha = float(alpha)
    if alpha == np.pi:
        return Disk(np.empty((0, 3)), *(np.empty(0) for _ in range(4)))

    x, w = np.polynomial.legendre.leggauss(order)
    span = np.pi - alpha
    lat = np.repeat(np.pi / 2 * x, order)
    # Distances from the two edges of the visible, illuminated lune.
    a = np.tile(span / 2 * (1 + x), order)
    b = np.tile(span / 2 * (1 - x), order)
    c = np.cos(lat)
    mu_in = c * np.sin(b)
    mu_out = c * np.sin(a)
    normal = np.column_stack((c * np.cos(a), np.sin(lat), mu_out))
    azimuth = np.arctan2(abs(normal[:, 1]) * np.sin(alpha),
                         np.cos(alpha) - mu_in * mu_out)
    weight = np.outer(w, w).ravel() * (span / 4) * c * mu_out
    return Disk(normal, mu_in, mu_out, azimuth, weight)
