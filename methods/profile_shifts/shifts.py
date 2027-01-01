"""Preserve the static quadrature and reflection symmetry in a velocity table."""

from typing import NamedTuple

import numpy as np
from exojax.utils.indexing import npgetix


class Table(NamedTuple):
    profiles: np.ndarray
    factor: np.ndarray
    lower: np.ndarray
    fraction: np.ndarray


def prepare(nodes, weights, profiles, shifts, *, reference=None):
    """Prepare opposite Doppler shifts on an even rest profile.

    The last axes of profiles are (velocity node, frequency bin). The caller
    supplies samples on a reflection-symmetric frequency quadrature. Keep
    the static discrete area of each line, which need not equal one.
    """
    grid, w, p, v = (np.asarray(a, float) for a in (nodes, weights, profiles, shifts))
    if (
        grid.ndim != 1 or grid.size < 3 or grid.size % 2 == 0
        or w.ndim != 1 or not w.size or p.shape[-2:] != (grid.size, w.size)
    ):
        raise ValueError("Expected odd velocity nodes and matching spectral bins")
    if not all(np.isfinite(a).all() for a in (grid, w, p, v)):
        raise ValueError("Nonfinite samples or coordinates")
    if (
        np.any(w <= 0) or np.any(np.diff(grid) <= 0) or np.any(p < 0)
        or not np.array_equal(w, w[::-1]) or not np.array_equal(grid, -grid[::-1])
    ):
        raise ValueError("Require symmetric quadrature and nodes, nonnegative samples")
    if np.any(np.abs(v) > grid[-1]):
        raise ValueError("Requested velocity exceeds the tabulation")

    mid = grid.size // 2
    out = 0.5 * p + 0.5 * p[..., ::-1, ::-1]
    center = out[..., mid, :]
    if reference is not None:
        ref = np.asarray(reference, float)
        if (
            ref.shape != center.shape or not np.isfinite(ref).all()
            or not np.array_equal(ref, ref[..., ::-1]) or np.any(ref < 0)
        ):
            raise ValueError("Require an even, finite and conformable reference")
        # Remove the same zero-point difference at every velocity.
        out += (ref - center)[..., None, :]
        center[...] = ref
        if np.any(out < 0):
            raise ValueError("Static correction would make a profile negative")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        area = out @ w
        if np.any(area <= 0) or not np.isfinite(area).all():
            raise ValueError("Missing or nonfinite line area")
        factor = area[..., mid, None] / area
        out *= factor[..., None]
    if np.any(factor <= 0) or not np.allclose(out @ w, area[..., mid, None], rtol=1e-12, atol=0):
        raise ArithmeticError("Lost discrete area")

    frac, i = npgetix(v, grid)
    last = i == grid.size - 1
    return Table(out, factor, i - last, np.where(last, 1.0, frac))
