"""Bounds on signed responses to translated template intervals."""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


def interval_scores(lower, upper):
    """Prepare a bank of lower and upper template rows on a uniform grid.

    The returned function maps a signed kernel w to upper scores for every
    valid integer offset j. The sampled indices are j + arange(len(w)).
    """
    lo, hi = (np.asarray(x, float) for x in (lower, upper))
    if lo.ndim != 2 or lo.shape != hi.shape or not lo.size:
        raise ValueError("Expected two nonempty matrices of matching shape")
    if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all()):
        raise ValueError("Invalid bounds")
    size = lo.shape[1]
    n = next_fast_len(size, real=True)
    left, right = rfft(lo, n), rfft(hi, n)

    def scores(weights):
        w = np.asarray(weights, float)
        if w.ndim != 1 or not 0 < w.size <= size or not np.isfinite(w).all():
            raise ValueError("Expected a finite kernel within the template width")
        # Circular and linear correlations agree on the valid offsets.
        pos = rfft(np.maximum(w, 0), n).conj()
        neg = rfft(np.minimum(w, 0), n).conj()
        return irfft(right * pos + left * neg, n)[:, :size - w.size + 1]

    return scores


def peak_inside(scores, start, stop):
    """Maximize each linearly interpolated score on its own closed interval."""
    y = np.asarray(scores, float)
    if y.ndim != 2 or not y.size or not np.isfinite(y).all():
        raise ValueError("Expected a finite matrix")
    row = np.arange(y.shape[0])
    a, b = (np.broadcast_to(np.asarray(x, float), row.shape) for x in (start, stop))
    if not ((0 <= a) & (a <= b) & (b <= y.shape[1] - 1)).all():
        raise ValueError("Offset range outside sampled support")

    def endpoint(x):
        i = x.astype(int)
        r = x - i
        return (1 - r) * y[row, i] + r * y[row, np.minimum(i + 1, y.shape[1] - 1)]

    best = np.maximum(endpoint(a), endpoint(b))
    first = np.ceil(a).astype(int)
    count = b.astype(int) - first + 1
    if count.max():
        j = np.arange(count.max())
        valid = j < count[:, None]
        k = np.where(valid, first[:, None] + j, 0)
        best = np.maximum(best, np.where(valid, y[row[:, None], k], -np.inf).max(axis=1))
    return best
