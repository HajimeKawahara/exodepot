"""Audit tabulated collision pairs before adding estimates or reverse rates."""

from typing import NamedTuple

import numpy as np


class Coverage(NamedTuple):
    covered: np.ndarray
    outside: np.ndarray
    missing: np.ndarray


def coverage(requested, pairs, bounds_k, temperature_k):
    """Partition requested pairs for one collider at each temperature.

    Use a strict upper triangular boolean mask and one zero-based (i, j),
    i < j, per table row with inclusive [min, max] temperature bounds in K.
    Each output mask has shape temperature_k.shape + requested.shape.
    """
    want, ij = np.asarray(requested), np.asarray(pairs)
    bounds, t = np.asarray(bounds_k), np.asarray(temperature_k)
    if want.ndim != 2 or want.shape[0] != want.shape[1] or want.dtype != bool:
        raise ValueError("Expected a square boolean request mask")
    if np.tril(want).any():
        raise ValueError("Request each pair once above the diagonal")
    if ij.shape == bounds.shape == (0,):
        ij, bounds = np.empty((0, 2), int), np.empty((0, 2))
    if ij.ndim != 2 or ij.shape[1] != 2 or ij.dtype.kind not in "iu":
        raise ValueError("Expected integer index pairs")
    i, j = ij.T
    invalid = (i < 0) | (i >= j) | (j >= len(want))
    if invalid.any() or len(np.unique(ij, axis=0)) != len(ij):
        raise ValueError("Require distinct pairs with 0 <= i < j < level count")
    if bounds.shape != ij.shape or any(
        x.dtype.kind not in "iuf" or not np.all(np.isfinite(x) & (x > 0))
        for x in (bounds, t)
    ):
        raise ValueError(
            "Supply positive finite temperatures and one interval per pair"
        )
    lo, hi = bounds.T
    if (lo > hi).any():
        raise ValueError("Reversed temperature bounds")

    listed = np.zeros_like(want)
    listed[i, j] = True
    covered = np.zeros(t.shape + want.shape, bool)
    covered[..., i, j] = want[i, j] & (t[..., None] >= lo) & (t[..., None] <= hi)
    outside = want & listed & ~covered
    return Coverage(covered, outside, np.broadcast_to(want & ~listed, covered.shape))
