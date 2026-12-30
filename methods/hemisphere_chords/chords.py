"""Angular quadrature of a single hemisphere boundary along straight rays."""

from typing import NamedTuple

import numpy as np


class Orientations(NamedTuple):
    projection: np.ndarray
    cosine: np.ndarray
    weight: np.ndarray


def hemisphere_chords(impact, start, stop, order=12, *, cosine=None):
    """Integrate functions of the sign history of p + u*z along each ray.

    The offset vector has length impact and is normal to the ray. The
    hemisphere axis projects to p on this vector and to u on the unit ray.
    The interval [start, stop] uses signed distance z from closest approach.
    Supply one-dimensional impacts and scalar or matching endpoints.

    Average over isotropic axes by default. A scalar forward cosine fixes
    u and averages over uniform azimuth. Outputs have a trailing node axis.
    Weights sum to one per ray. Ignore nodes with zero weight. The rule
    cannot integrate a separate dependence on the orientation itself.
    """
    b = np.asarray(impact, dtype=float)
    if b.ndim != 1 or not b.size or np.any(b <= 0):
        raise ValueError("Expected positive impacts")
    lo, hi = [np.broadcast_to(np.asarray(z, float), b.shape) for z in (start, stop)]
    if not np.isfinite([b, lo, hi]).all() or np.any(lo >= hi):
        raise ValueError("Expected finite ordered endpoints and impacts")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Expected a positive integer order")
    x, w = np.polynomial.legendre.leggauss(order)
    if cosine is None:
        low, high = np.arctan2([lo, hi], b)
        width = high - low
        angle = low[:, None] + width[:, None] * (1 + x) / 2
        # The sign is invariant to the projected axis length. Its isotropic
        # mean keeps these directions inside the unit disk near grazing.
        p = -b[:, None] * (np.pi / 4) * np.sin(angle)
        u = (np.pi / 4) * np.cos(angle)
        cross = width[:, None] * w / (4 * np.pi)
        fixed = (np.pi - width) / (2 * np.pi)
        return Orientations(
            np.c_[b, -b, p, -p],
            np.c_[b * 0, b * 0, u, -u],
            np.c_[fixed, fixed, cross, cross],
        )
    if not np.isscalar(cosine) or not 0 <= cosine <= 1:
        raise ValueError("Expected one forward direction cosine")
    if cosine == 1:
        nodes = (len(b), 1)
        return Orientations(np.zeros(nodes), np.ones(nodes), np.ones(nodes))
    extent = b * np.sqrt((1 - cosine) * (1 + cosine))
    with np.errstate(over="ignore"):
        low, high = np.arccos(np.clip(-cosine * np.stack([lo, hi]) / extent, -1, 1))
    width = high - low
    phi = low[:, None] + width[:, None] * (1 + x) / 2
    p = np.c_[extent, -extent, extent[:, None] * np.cos(phi)]
    return Orientations(
        p,
        np.full_like(p, cosine),
        np.c_[low, np.pi - high, width[:, None] * w / 2] / np.pi,
    )
