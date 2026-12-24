"""A conditional event budget for a cascade with a continuous energy loss."""

import numpy as np


def yield_ceiling(energy, weighted_rate, weighted_loss, cost):
    """Bound mean counted events per unit injected energy, at successive knots.

    Weighted event rate is piecewise linear. Weighted continuous loss is
    positive and nondecreasing on each interval. Both use the same positive
    weight. Leading axes are independent media. Cost is a lower bound on
    energy consumption per counted event and broadcasts over those axes.
    """
    x = np.asarray(energy, float)
    r = np.asarray(weighted_rate, float)
    d = np.asarray(weighted_loss, float)
    if x.ndim != 1 or x.size < 2 or x[0] < 0 or np.any(np.diff(x) <= 0):
        raise ValueError("provide increasing nonnegative energy knots")
    if r.shape[-1:] != x.shape or d.shape[-1:] != x.shape:
        raise ValueError("the last axis must correspond to energy")
    r, d = np.broadcast_arrays(r, d)
    gap = np.broadcast_to(np.asarray(cost, float), r.shape[:-1])[..., None]
    if not all(np.isfinite(a).all() for a in (x, r, d, gap)):
        raise ValueError("all inputs must be finite")
    if np.any(gap <= 0) or np.any(gap < x[0]):
        raise ValueError("the grid must start at or below each positive cost")
    if np.any(r < 0) or np.any(d <= 0) or np.any(np.diff(d, axis=-1) < 0):
        raise ValueError("check nonnegative rates and positive nondecreasing loss")

    # Max rate over min loss bounds the event intensity per energy lost.
    # Include the left-hand knot itself as a one-point first interval.
    peak = np.maximum(r, np.concatenate([r[..., :1], r[..., :-1]], axis=-1))
    floor = np.concatenate([d[..., :1], d[..., :-1]], axis=-1)
    small = peak <= floor
    with np.errstate(over="ignore", under="ignore"):
        b = np.divide(peak, floor, out=np.zeros_like(peak), where=small)
        inv = np.divide(floor, peak, out=np.zeros_like(peak), where=~small)
        ratio = np.where(small, b / (1 + gap * b), 1 / (gap + inv))
    return np.where(x < gap, 0.0, np.maximum.accumulate(ratio, axis=-1))
