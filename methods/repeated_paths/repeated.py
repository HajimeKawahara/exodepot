"""Group repeated segments and rays for a linear transfer sweep."""
from typing import NamedTuple

import numpy as np


class Paths(NamedTuple):
    layer: np.ndarray
    length: np.ndarray
    segment: np.ndarray
    offset: np.ndarray
    sample: np.ndarray
    boundary: np.ndarray
    weight: np.ndarray


def pack_paths(layer, length, count, sample, boundary, weight):
    """Sum weights of identical rays and index each active segment by (layer, length).

    Inputs layer, length and sample have shape (rays, slots). Each sample
    multiplies a local quantity before summing over rays. Only the leading
    count[r] slots on ray r are live. Boundary rows contain all remaining
    quantities that distinguish rays. Weight multiplies the whole-ray result.
    """
    i, n = np.asarray(layer), np.asarray(count)
    fields = [np.asarray(x) for x in (length, sample, boundary, weight)]
    if any(x.dtype.kind not in "iuf" for x in fields):
        raise ValueError("expected real arrays")
    d, s, b, w = (x.astype(np.float64, copy=False) for x in fields)
    if i.ndim != 2 or i.shape != d.shape or d.shape != s.shape:
        raise ValueError("expected aligned segment arrays")
    if n.shape != (len(i),) or w.shape != n.shape or b.ndim != 2 or len(b) != len(i):
        raise ValueError("expected one count, weight and boundary row per ray")
    if (i.dtype.kind not in "iu" or n.dtype.kind not in "iu"
            or np.any(n > i.shape[1]) or np.any(n < 0)):
        raise ValueError("invalid layer or count")
    live = np.arange(i.shape[1]) < n[:, None]
    if np.any(i[live] < 0) or np.any(i[live] > 2**53) or np.any(d[live] < 0):
        raise ValueError("invalid active segment")
    if not all(np.isfinite(a).all() for a in (d[live], s[live], b, w)):
        raise ValueError("nonfinite input")

    def groups(a):
        _, first, index = np.unique(a, axis=0, return_index=True, return_inverse=True)
        return first, index.ravel()

    first, ids = groups(np.column_stack([i[live], d[live]]))
    sequence = np.full(i.shape, -1, dtype=np.int64)
    sequence[live] = ids
    retain, group = groups(np.column_stack([sequence, b]))
    offset = np.cumsum(np.r_[0, n[retain].astype(np.int64)])
    sample_sum = np.zeros((len(retain), i.shape[1]))
    np.add.at(sample_sum, group, np.where(live, s, 0.0))
    weight_sum = np.bincount(group, weights=w, minlength=len(retain)).astype(float)
    if not np.isfinite(sample_sum).all() or not np.isfinite(weight_sum).all():
        raise ValueError("weight sum overflow")
    return Paths(
        i[live][first].astype(np.int64), d[live][first], sequence[retain][live[retain]],
        offset, sample_sum[live[retain]], b[retain], weight_sum,
    )
