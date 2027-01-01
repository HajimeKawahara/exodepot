"""Longitude coverage of a central ring above its two flanks."""

import numpy as np


def coverage(angles, fields, margin=0., nearest=False):
    """Return covered fraction, largest gap fraction and minimum raw excess.

    Supply three independent periodic grids in radians, center first.
    Fields have the same leading shape and a final longitude axis.
    Coverage requires the center to exceed both flanks by strictly
    more than margin. The last output tests even isolated contacts.
    """
    turn = 2*np.pi
    if len(angles) != 3 or len(fields) != 3 or not np.isfinite(margin):
        raise ValueError("Expected three rings and a finite threshold")
    rings, breaks = [], []
    for phi, values in zip(angles, fields):
        x, y = np.asarray(phi, float) % turn, np.asarray(values, float)
        if x.ndim != 1 or x.size < 2 or y.shape != np.shape(fields[0])[:-1]+x.shape:
            raise ValueError("Check the grid and field shapes")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite coordinates or fields")
        order = np.argsort(x)
        x, y = x[order], y[..., order]
        dx = np.diff(np.r_[x, x[0]+turn])
        if (dx <= 0).any():
            raise ValueError("Repeated longitude")
        rings.append((x, y))
        breaks.append((x+dx/2) % turn if nearest else x)
    edge = np.unique(np.concatenate(breaks+[[0., turn]]))
    length = np.diff(edge)
    pos = edge[:-1]+length/2 if nearest else edge

    def at(x, y):
        j = np.searchsorted(x, pos, side="right")-1
        k = (j+1) % len(x)
        a = ((pos-x[j]) % turn)/((x[k]-x[j]) % turn)
        if nearest:
            return y[..., np.where(a < .5, j, k)]
        return y[..., j]+(y[..., k]-y[..., j])*a

    center, south, north = [at(*r) for r in rings]
    excess = center-np.maximum(south, north)
    minimum = excess.min(-1)
    left, right = 0., 1.
    for flank in (south, north):
        z = center-flank-margin
        a, b = (z, z) if nearest else (z[..., :-1], z[..., 1:])
        cross = (a > 0) != (b > 0)
        root = np.divide(a, a-b, out=np.zeros_like(a), where=cross)
        left = np.maximum(left, np.where(a > 0, 0., np.where(cross, root, 1.)))
        right = np.minimum(right, np.where(b > 0, 1., np.where(cross, root, 0.)))

    use = right > left
    fraction = (np.maximum(right-left, 0.)*length).sum(-1)/turn
    start, end = edge[:-1]+left*length, edge[:-1]+right*length
    last = np.maximum.accumulate(np.where(use, end, -np.inf), axis=-1)
    prev = np.roll(last, 1, axis=-1)
    prev[..., 0] = -np.inf
    prev = np.where(np.isfinite(prev), prev, last[..., -1:]-turn)
    gap = np.max(np.where(use, start-prev, 0.), axis=-1)
    return np.clip(fraction, 0., 1.), np.where(use.any(-1), gap/turn, 1.), minimum
