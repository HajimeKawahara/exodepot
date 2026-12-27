"""Ordered path lengths through radial grids separated by cones about one axis."""

from typing import NamedTuple

import numpy as np


class Paths(NamedTuple):
    layer: np.ndarray
    length: np.ndarray
    surface_cosine: np.ndarray


class LocatedPaths(NamedTuple):
    layer: np.ndarray
    length: np.ndarray
    surface_cosine: np.ndarray
    start: np.ndarray


def zoned_shell_paths(
    radii, cuts, impact, projection, cosine, *, shell_paths=None, return_start=False
):
    """Clip straight rays to piecewise spherical layers above an opaque core.

    Each zone owns an increasing vector of radii, innermost first. The
    common first radius is the core. A single radius gives an empty zone.
    Increasing cuts in the cosine of polar angle separate successive zones.
    For a ray r(z) = r0 + z d, r0 is perpendicular to the unit direction d.
    Pass one impact |r0| per ray. The projection of r0 and the cosine of d
    along the symmetry axis may each be a scalar or one number per ray.

    An optional shell_paths(radius, impact) receives decreasing radial
    boundaries and returns ordered length and hits_core arrays as in
    exojax.rt.spherical_shell_paths. Cone clipping still runs in NumPy.

    Layers are numbered consecutively in zone order. Lengths are in the input
    length unit and ordered by increasing z, with zero padding. Set
    return_start=True to include the signed z coordinate of each segment
    entrance. Start is zero in padding. A layer may occur
    more than once. Surface cosines are NaN for rays missing the opaque core.
    """
    edges = [np.asarray(r, float) for r in radii]
    cuts = np.asarray(cuts, float)
    if (
        not edges
        or cuts.shape != (len(edges) - 1,)
        or not np.all(np.diff(np.r_[-1.0, cuts, 1.0]) > 0)
    ):
        raise ValueError("Supply increasing interior cuts between zones.")
    for r in edges:
        if (
            r.ndim != 1
            or not r.size
            or not np.isfinite(r).all()
            or r[0] <= 0
            or r[0] != edges[0][0]
            or np.any(np.diff(r) <= 0)
        ):
            raise ValueError("Radii must increase from the same positive core.")
    shells = np.unique(np.concatenate(edges))
    core, outer = shells[0], shells[-1]
    if outer == core:
        raise ValueError("At least one layer is required.")

    b = np.asarray(impact, float)
    p, d = (np.broadcast_to(np.asarray(x, float), b.shape) for x in (projection, cosine))
    if (
        b.ndim != 1
        or not b.size
        or not np.isfinite([b, p, d]).all()
        or np.any(b < 0)
        or np.any(abs(d) > 1)
        or np.any(abs(p) > b * (np.sqrt(1 - d * d) + 1e-13))
    ):
        raise ValueError("Invalid ray coordinates or axis projections.")

    # The near surface fixes the ray origin for core hits.
    zcore = np.sqrt(np.maximum(core - b, 0) * (core + b))
    if shell_paths is None:
        r = shells[None, 1:]
        radial = np.sqrt(np.maximum(r - b[:, None], 0) * (r + b[:, None]))
        front = radial[:, -1]
        hits = b < core
        back = np.where(hits, zcore, -front)
        points = [-radial, radial, back[:, None]]
    else:
        paths = shell_paths(shells[::-1].copy(), b)
        length = np.asarray(paths.length, float)
        hits = np.asarray(paths.hits_core, bool)
        n = len(shells) - 1
        if length.shape != (len(b), 2 * n) or not np.array_equal(hits, b < core):
            raise ValueError("Incompatible shell visits or core mask.")
        if not np.isfinite(length).all() or np.any(length < 0):
            raise ValueError("Shell lengths must be finite and nonnegative.")
        back = np.where(hits, zcore, -length[:, :n].sum(axis=1))
        z = back[:, None] + np.cumsum(length, axis=1)
        front = z[:, -1]
        points = [back[:, None], z]
    surface = np.where(hits, (p + d * back) / core, np.nan)
    # (p+d*z)^2 = c^2 (b^2+z^2). Each root can split an interval.
    # Reclassifying midpoints makes extra cuts on the other nappe harmless.
    for c in np.unique(abs(cuts)):
        a = (d - c) * (d + c)
        h = p * p + a * b * b
        q = -p * d - np.copysign(c * np.sqrt(np.maximum(h, 0)), p * d)
        for num, den in ((q, a), ((p - c * b) * (p + c * b), q)):
            z = np.divide(num, den, out=back.copy(), where=(h >= 0) & (den != 0))
            points.append(z[:, None])
    z = np.clip(np.concatenate(points, axis=1), back[:, None], front[:, None])
    z.sort(axis=1)
    length = np.diff(z)
    mid = z[:, :-1] + 0.5 * length
    radius = np.hypot(b[:, None], mid)
    mu = (p[:, None] + d[:, None] * mid) / radius
    zone = np.searchsorted(cuts, np.where(b[:, None] == 0, d[:, None], mu), side="right")
    layer = np.full(zone.shape, -1)
    offset = 0
    for i, r in enumerate(edges):
        keep = (zone == i) & (radius < r[-1]) & (length > 0)
        if len(r) > 1:
            layer[keep] = offset + np.searchsorted(r[1:], radius[keep], side="right")
        offset += len(r) - 1

    # Discard vacuum segments and preserve flight order within each ray.
    hit = layer >= 0
    ray, col = np.nonzero(hit)
    slot = np.cumsum(hit, axis=1)[ray, col] - 1
    shape = (len(b), 1 + slot.max(initial=0))
    labels = np.zeros(shape, int)
    widths = np.zeros(shape)
    labels[ray, slot] = layer[ray, col]
    widths[ray, slot] = length[ray, col]
    if return_start:
        start = np.zeros(shape)
        start[ray, slot] = z[ray, col]
        return LocatedPaths(labels, widths, surface, start)
    return Paths(labels, widths, surface)
