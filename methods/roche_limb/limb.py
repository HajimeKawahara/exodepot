"""Tangent points of a projected, rigidly rotating Roche star."""

import numpy as np


def tangent(angle, spin, rotation):
    """Surface points in equatorial radii at prescribed outward sky normals.

    The observer is on +z. The normal makes angle (radians) from +x toward
    +y. Return an array of shape angle.shape + (3,). The spin is a unit
    vector. The rotation parameter is Omega**2 R_eq**3 / (G M) in [0, 0.4].
    """
    a = np.asarray(angle, dtype=float)
    axis = np.asarray(spin, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Expected finite angles")
    if axis.shape != (3,) or not np.isclose(axis @ axis, 1, atol=1e-12, rtol=0):
        raise ValueError("Expected a unit spin vector")
    if np.ndim(rotation) != 0 or not 0 <= rotation <= 0.4:
        raise ValueError("Expected rotation in [0, 0.4]")
    w = float(rotation)
    n = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=-1)
    s = n @ axis
    lo, hi = 1 / (1 + w / 2), 1.0
    for _ in range(50):
        r = (lo + hi) * 0.5
        x = w * r**3
        # The inverse gravity tensor sends n to a multiple of n - x*s*axis.
        norm = np.sqrt(1 - x * (2 - x) * s**2)
        cosine = (1 - x) * s / norm
        inner = 1 / r + 0.5 * w * r**2 * (1 - cosine**2) > 1 + w / 2
        lo, hi = np.where(inner, r, lo), np.where(inner, hi, r)
    return (r / norm)[..., None] * (n - (x * s)[..., None] * axis)
