"""Project uniform precession about a fixed spin into the transit frame."""
from typing import NamedTuple

import numpy as np


class View(NamedTuple):
    pole: np.ndarray
    impact: np.ndarray
    obliquity: np.ndarray
    frame: np.ndarray


def project(spin, pole, scaled_axis, angle):
    """Rotate a unit orbit pole by a signed angle in radians and project it.

    Spin and initial pole have shape (3,). The observer is at +z.
    The orthogonal matrix on the last two axes of frame maps the current
    transit x,y axes into the fixed sky axes. Positive x follows the planet.
    Obliquity is measured from projected pole toward +x, modulo 2*pi.
    """
    s = np.asarray(spin, dtype=float)
    n = np.asarray(pole, dtype=float)
    u = np.asarray(angle, dtype=float)
    for axis in (s, n):
        if axis.shape != (3,) or not np.isclose(axis @ axis, 1, rtol=0, atol=1e-12):
            raise ValueError("Expected a unit vector of length three")
    if np.ndim(scaled_axis) or not np.isfinite(scaled_axis) or scaled_axis <= 0:
        raise ValueError("Expected a finite positive a/R")
    if not np.isfinite(u).all():
        raise ValueError("Expected finite angles")
    p = (n + np.sin(u)[..., None] * np.cross(s, n)
         + 2 * np.sin(u / 2)[..., None]**2 * ((s @ n) * s - n))
    norm = np.hypot(p[..., 0], p[..., 1])
    if np.any(norm < 1e-10) or np.hypot(*s[:2]) < 1e-10:
        raise ValueError("Projected obliquity is singular along the line of sight")
    y = p[..., :2] / norm[..., None]
    x = np.stack((y[..., 1], -y[..., 0]), axis=-1)
    lam = np.arctan2(x @ s[:2], y @ s[:2])
    return View(p, scaled_axis * p[..., 2], lam, np.stack((x, y), axis=-1))
