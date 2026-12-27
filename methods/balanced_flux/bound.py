"""Sharp energy transport limit for a relaxed steady mass budget."""
import numpy as np


def max_export(capacity, lower, upper):
    """Maximize net outward energy with zero net mass.

    For each face, total absolute mass flow is bounded by capacity.
    Both directions can coexist and choose any specific energy in
    [lower, upper] independently. All inputs broadcast over the faces.
    """
    args = (capacity, lower, upper)
    if any(np.iscomplexobj(v) for v in args):
        raise ValueError("Real inputs required")
    c, lo, hi = (v.ravel() for v in np.broadcast_arrays(*[np.asarray(t, float) for t in args]))
    if not all(np.isfinite(v).all() for v in (c, lo, hi)):
        raise ValueError("Nonfinite face data")
    if np.any(c < 0) or np.any(lo > hi):
        raise ValueError("Invalid capacity or specific energy interval")
    if not np.any(c):
        return 0.0
    # The Lagrange multiplier for net mass is a weighted median of midpoints.
    mid = 0.5 * lo + 0.5 * hi
    order = np.argsort(mid)
    weights = np.cumsum(c[order] / c.max())
    offset = mid[order[np.searchsorted(weights, weights[-1] / 2)]]
    return float(c @ np.maximum(hi - offset, offset - lo))
