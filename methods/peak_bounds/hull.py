"""Bracket maxima of pointwise suprema on a rectangle mesh."""

from itertools import product

import numpy as np


def peak_bounds(sample, x, y, curvature, levels, *, cells=None):
    """Refine rectangles that can still attain each requested maximum.

    sample(points, level) returns lower and upper arrays (n_points, k).
    curvature[j] bounds the negative second derivatives along x and y
    for every smooth member of family j. Each row of the result gives
    the best lower and upper bounds so far for one of the k maxima.
    """
    x, y, c = (np.asarray(z, float) for z in (x, y, curvature))
    if any(a.ndim != 1 or a.size < 2 or not np.all(np.isfinite(a))
           or np.any(np.diff(a) <= 0.) for a in (x, y)):
        raise ValueError("Supply finite, strictly increasing grids.")
    if c.ndim != 2 or c.shape[1] != 2 or not c.size or np.any(c < 0.) or not np.all(np.isfinite(c)):
        raise ValueError("Expected nonnegative finite curvature bounds with shape (k, 2).")
    if not isinstance(levels, (int, np.integer)) or levels < 1:
        raise ValueError("Use at least one level including the initial grid.")
    shape = (x.size-1, y.size-1, len(c))
    use = np.ones(shape, bool) if cells is None else np.asarray(cells)
    if use.shape != shape or use.dtype != bool or not np.all(use.any(axis=(0, 1))):
        raise ValueError("Supply a boolean cell mask covering each output.")
    i, j = np.nonzero(use.any(axis=-1))
    active = use[i, j]
    a, b = np.c_[x[i], y[j]], np.c_[x[i+1], y[j+1]]
    corners = np.array(list(product((False, True), repeat=2)))
    lo, hi = np.full(len(c), -np.inf), np.full(len(c), np.inf)
    for level in range(levels):
        vertices = np.where(corners, b[:, None], a[:, None])
        points, index = np.unique(vertices.reshape(-1, 2), axis=0, return_inverse=True)
        lower, upper = (np.asarray(z, float) for z in sample(points, level))
        if any(z.shape != (len(points), len(c)) or not np.all(np.isfinite(z))
               for z in (lower, upper)) or np.any(lower > upper):
            raise ValueError("Supply ordered finite brackets for each point and family.")

        def maximum(values):
            return values[index.reshape(-1, 4)].max(axis=1)

        lo = np.maximum(lo, np.where(active, maximum(lower), -np.inf).max(axis=0))
        bound = maximum(upper) + ((b-a)**2 @ c.T)/8.
        hi = np.minimum(hi, np.maximum(lo, np.where(active, bound, -np.inf).max(axis=0)))
        if np.any(lo > hi):
            raise ValueError("Inconsistent sample or curvature bounds.")
        active &= bound > lo
        keep = active.any(axis=1)
        if level+1 == levels or not keep.any():
            break
        mid = (a[keep, None]+b[keep, None])/2.
        a = np.where(corners, mid, a[keep, None]).reshape(-1, 2)
        b = np.where(corners, b[keep, None], mid).reshape(-1, 2)
        active = np.repeat(active[keep], 4, axis=0)
    return np.column_stack((lo, hi))
