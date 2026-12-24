"""Sky intersection and local gravity for a rigidly rotating Roche star."""

from typing import NamedTuple

import numpy as np


class Surface(NamedTuple):
    visible: np.ndarray
    z: np.ndarray
    mu: np.ndarray
    gravity: np.ndarray
    redshift: np.ndarray


def project_roche(x, y, spin, rotation):
    """Intersect sky rays with the near side of a rotating stellar surface.

    Use equatorial radius for coordinates, +z toward the observer, and
    a unit rotation axis (sx, sy, sz). The parameter rotation is
    Omega**2 * R_eq**3 / (G * M). Gravity is in G*M/R_eq**2 units.
    Redshift is the receding velocity in units of Omega*R_eq.
    All fields vanish off the projected disk.
    """
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    axis = np.asarray(spin, float)
    if axis.shape != (3,) or not np.isclose(axis @ axis, 1, atol=1e-12, rtol=0):
        raise ValueError("Expected a unit spin vector")
    if np.ndim(rotation) != 0 or not 0 <= rotation <= 0.4:
        raise ValueError("Expected 0 <= rotation <= 0.4")
    if not np.all(np.isfinite(x) & np.isfinite(y)):
        raise ValueError("Expected finite sky coordinates")
    w = float(rotation)
    sx, sy, sz = axis
    inside = np.maximum(abs(x), abs(y)) <= 1
    x, y = np.where(inside, x, 0), np.where(inside, y, 0)
    xy = x * x + y * y
    edge = np.sqrt(np.maximum(0, 1 - xy))
    cross = sx * x + sy * y

    # Inside the unit ball F = r^2 - L^-2 is negative in the star.
    # F''/2 >= 1 - w - 3*w**2 > 0, so the minimum separates both roots.
    def level(z):
        d = cross + sz * z
        return 1 + 0.5 * w * (1 - xy - z * z + d * d)

    def residual(z):
        return xy + z * z - level(z) ** -2

    lo, hi = -edge, edge
    for _ in range(46):
        z = 0.5 * (lo + hi)
        slope = z - w * (z - sz * (cross + sz * z)) / level(z) ** 3
        lo, hi = np.where(slope < 0, z, lo), np.where(slope < 0, hi, z)
    lo, hi = 0.5 * (lo + hi), edge
    visible = inside & (xy <= 1) & (residual(lo) <= 0)
    for _ in range(46):
        z = 0.5 * (lo + hi)
        below = residual(z) <= 0
        lo, hi = np.where(below, z, lo), np.where(below, hi, z)
    z = 0.5 * (lo + hi)

    # The potential gradient points along the outward surface normal.
    d = cross + sz * z
    radial = np.where(visible, xy + z * z, 1) ** -1.5 - w
    gx, gy, gz = (radial * u + w * d * s for u, s in zip((x, y, z), axis))
    g = np.sqrt(gx * gx + gy * gy + gz * gz)
    mu = np.clip(gz / np.where(visible, g, 1), 0, 1)
    return Surface(
        visible, *(np.where(visible, a, 0) for a in (z, mu, g, sy * x - sx * y))
    )
