"""Azimuth-averaged one-way currents and the exchange of a passive fraction."""

import numpy as np


def _real(value):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Expected finite real numbers.")
    return a.astype(float, copy=False)


def currents(mean, amplitude):
    """Positive and negative magnitudes of mean + amplitude*cos(phi), averaged over phi."""
    m, a = np.broadcast_arrays(_real(mean), np.abs(_real(amplitude)))
    # For reversals the smaller current is a*(sin(t)-t*cos(t))/pi.
    # atan2 retains accuracy for a very small reversing arc.
    d = np.maximum(a - np.abs(m), 0.)
    q = np.divide(d, a, where=a > 0, out=np.zeros_like(a))
    t = np.arctan2(np.sqrt(q * (2. - q)), 1. - q)
    s = t*t
    arc = np.where(t < .08,
                   t*s*(1./3 - s*(1./30 - s*(1./840 - s/45360))),
                   np.sin(t) - t*np.cos(t))
    back = a * (arc / np.pi)
    return back + np.maximum(m, 0.), back + np.maximum(-m, 0.)


def generator(inventory, incoming, *, rtol=1e-10):
    """Return Q for dx/dt = Q @ x. incoming[i,j] flows from j to i in units of inventory/time."""
    w, f = _real(inventory), _real(incoming)
    if w.ndim != 1 or not w.size or f.shape != (w.size, w.size):
        raise ValueError("Check inventory and current shapes.")
    if np.any(w <= 0) or np.any(f < 0) or np.any(f.diagonal()):
        raise ValueError("Require positive inventories, nonnegative transfers and zero diagonal.")
    if np.ndim(rtol) or not 0 <= _real(rtol) < 1:
        raise ValueError("Expected 0 <= rtol < 1.")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        a, b = f.sum(axis=1), f.sum(axis=0)
        if np.any(np.abs(a - b) > rtol * np.maximum(a, b)):
            raise ValueError("Each cell must have equal inward and outward current.")
        q = f / w[:, None]
        np.fill_diagonal(q, -q.sum(axis=1))
    return q
