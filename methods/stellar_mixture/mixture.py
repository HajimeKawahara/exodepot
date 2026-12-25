"""Bound a signed sum of ratios of independently mixed stellar spectra."""
from typing import NamedTuple
import numpy as np


class Bound(NamedTuple):
    value: float
    upper: float
    disk: np.ndarray
    chord: int


def support(signed_depth, disk, chord):
    """Bracket max sum(signed_depth * chord_flux / disk_flux).

    Columns are vertices. Each mixture uses common weights across channels.
    The witness gives disk weights and the index of one chord column.
    """
    h, d, n = [np.asarray(v, float) for v in (signed_depth, disk, chord)]
    if (h.ndim != 1 or d.ndim != 2 or n.ndim != 2 or d.shape[0] != h.size
            or n.shape[0] != h.size or not d.size or not n.size):
        raise ValueError("Expected a channel vector and nonempty column spectra.")
    if any(not np.isfinite(x).all() for x in (h,d,n)) or d.min() <= 0 or n.min() < 0:
        raise ValueError("Use finite data, positive disk and nonnegative chord spectra.")
    # Factor out grey variation before bounding the reciprocal curvature.
    weight = np.abs(h)
    scale = weight @ d / weight.sum() if weight.any() else d.mean(axis=0)
    a = d / scale
    r = 1 / scale
    center = .5 * (a.min(axis=1) + a.max(axis=1))[:, None]
    tangent = (2 - a / center) / center
    left, right = np.triu_indices(len(r))
    dr = r[right] - r[left]
    best, upper = -np.inf, -np.inf
    for k, spectrum in enumerate(n.T):
        q = h * spectrum
        v = np.maximum(q, 0) @ (1 / a) + np.minimum(q, 0) @ tangent
        dv = v[right] - v[left]
        # Upper boundary of the planar hull. Diagonal pairs include vertices.
        curve = 2 * dr * dv
        slope = dr * v[left] + dv * r[left]
        t = np.clip(np.divide(-slope, curve, out=np.zeros_like(dr), where=curve < 0), 0, 1)
        values = (r[left] + t*dr) * (v[left] + t*dv)
        j = np.argmax(values)
        upper = max(upper, values[j])
        p = np.zeros_like(r)
        p[left[j]] += (1-t[j]) * r[left[j]]
        p[right[j]] += t[j] * r[right[j]]
        p /= p.sum()
        feasible = q @ (1 / (d @ p))
        middle = q @ (1 / d.mean(axis=1))
        if middle > feasible:
            p.fill(1 / len(p))
            feasible = middle
        vertices = q @ (1 / d)
        if vertices.max() > feasible:
            p.fill(0)
            p[vertices.argmax()] = 1
            feasible = vertices.max()
        if feasible > best:
            best, witness, index = feasible, p, k
    if not np.isfinite([best,upper]).all():
        raise FloatingPointError("Rescale the spectra and weights.")
    return Bound(float(best), float(max(upper,best)), witness, index)
