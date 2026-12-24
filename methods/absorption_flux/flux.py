"""Bound an absorption measurement per unit of absolute Doppler displacement."""

import numpy as np


def _check(x):
    x = np.asarray(x, float)
    if x.ndim == 0 or not x.shape[-1] or np.any(x < 0) or not np.isfinite(x).all():
        raise ValueError("Expected finite nonnegative samples on the last axis")
    return x


def variation(depth, spacing):
    """Limit the summed positive or negative depth change per absolute shift."""
    v = float(spacing)
    if not 0 < v < np.inf:
        raise ValueError("Expected positive finite spacing")
    s = np.sqrt(_check(depth))
    d = np.diff(s, axis=-1, prepend=0., append=0.)
    up = (s * np.maximum(d[..., :-1], 0.)).sum(axis=-1)
    down = (s * np.maximum(-d[..., 1:], 0.)).sum(axis=-1)
    return 2 * np.maximum(up, down) / v


def sensitivity(weights, initial=None):
    """Coefficient for one ray, with or without known initial total depth."""
    w = np.asarray(weights, float)
    if not w.ndim or not w.shape[-1] or not np.isfinite(w).all():
        raise ValueError("Expected finite signed weights")
    add, remove = np.maximum(w, 0.), np.maximum(-w, 0.)
    if initial is not None:
        t = _check(initial)
        add = add * np.exp(-t)
        remove = remove * np.divide(-np.expm1(-t), t, out=np.zeros_like(t), where=t > 0)
    return add.max(axis=-1) + remove.max(axis=-1)
