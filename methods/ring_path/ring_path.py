"""Largest minimum contrast along a closed, latitude-varying path."""

import numpy as np


def ring_path(score):
    """Return fixed-ring, adjacent-path and independent-longitude margins.

    The trailing axes are ordered latitude and periodic longitude.
    Traverse one full turn. In each longitude cell stay at one latitude.
    At each knot the incoming and outgoing latitudes may differ by one
    index. Both must clear the requested margin. The closing knot
    obeys the same rule. Compare the outputs with a threshold using >.
    """
    x = np.asarray(score, float)
    if x.ndim < 2 or x.shape[-2] < 1 or x.shape[-1] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite latitude by longitude scores")
    n = x.shape[-2]
    best = np.where(np.eye(n, dtype=bool), np.inf, -np.inf)
    for knot in np.moveaxis(x, -1, 0):
        # Track the best minimum by starting and current latitude.
        arrivals = np.minimum(best, knot[..., None, :])
        steps = arrivals.copy()
        steps[..., 1:] = np.maximum(steps[..., 1:], arrivals[..., :-1])
        steps[..., :-1] = np.maximum(steps[..., :-1], arrivals[..., 1:])
        best = np.minimum(steps, knot[..., None, :])
    closed = np.diagonal(best, axis1=-2, axis2=-1).max(-1)
    return x.min(-1).max(-1), closed, x.max(-2).min(-1)
