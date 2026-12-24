"""Incident rays from a convex, moving source at finite distance."""

from typing import NamedTuple

import numpy as np


class Rays(NamedTuple):
    direction: np.ndarray
    mu: np.ndarray
    solid_angle: np.ndarray
    projected: np.ndarray
    redshift: np.ndarray


def surface_rays(position, normal, area, velocity, receiver, face, motion):
    """Return one ray per source element, propagating toward an external point.

    Supply (N, 3) source positions, outward unit normals and velocities,
    and (N,) physical area weights. The receiver position, outward unit
    normal and velocity have shape (3,). Use a single Cartesian frame.
    Redshift is a recession speed in the input velocity unit.
    """
    x, n, a, v, r, f, u = args = tuple(
        np.asarray(t, float)
        for t in (position, normal, area, velocity, receiver, face, motion)
    )
    if x.ndim != 2 or x.shape[1] != 3 or n.shape != x.shape or v.shape != x.shape:
        raise ValueError("Expected (N, 3) source vectors")
    if a.shape != x.shape[:1] or np.any(a < 0):
        raise ValueError("Expected a nonnegative area per source element")
    if any(z.shape != (3,) for z in (r, f, u)):
        raise ValueError("Expected three receiver vectors")
    if not all(np.isfinite(z).all() for z in args):
        raise ValueError("Expected finite inputs")
    if abs(f @ f - 1) > 1e-10 or np.any(abs((n * n).sum(1) - 1) > 1e-10):
        raise ValueError("Both surfaces need unit normals")

    delta = r - x
    distance = np.linalg.norm(delta, axis=1)
    if np.any(distance == 0):
        raise ValueError("The receiver coincides with an emitter")
    ray = delta / distance[:, None]
    mu = np.clip((ray * n).sum(1), 0, 1)
    omega = a * mu / distance**2
    incident = np.clip(-(ray @ f), 0, 1)
    speed = (ray * (u - v)).sum(1)
    return Rays(ray, mu, omega, omega * incident, speed)
