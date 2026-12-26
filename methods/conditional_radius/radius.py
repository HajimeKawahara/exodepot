"""Check a Gaussian mixture along a fixed axis, then in the orthogonal space."""
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr, softmax
from scipy.stats import chi2, ncx2


class Check(NamedTuple):
    axis_cdf: float
    radius_cdf: float
    axis_p: float
    radius_p: float
    combined_p: float


def check(axis, radius2, dim, means, offsets2, log_weights):
    """Use unit noise and dim coordinates perpendicular to the chosen axis.

    Each component gives a mean on the axis and the squared norm of its
    perpendicular mean. Supply the log weights before seeing either statistic.
    """
    if np.ndim(axis) or np.ndim(radius2) or not np.all(np.isfinite([axis, radius2])):
        raise ValueError("Expected finite scalar measurements")
    if radius2 < 0 or not isinstance(dim, (int, np.integer)) or dim < 1:
        raise ValueError("Expected a squared norm and a positive integer dimension")
    m, b, w = [np.asarray(x, dtype=float) for x in (means, offsets2, log_weights)]
    if m.ndim != 1 or not m.size or m.shape != b.shape or m.shape != w.shape:
        raise ValueError("Use one vector of each quantity with the same length")
    if not (np.isfinite(m).all() and np.isfinite(b).all() and (b >= 0).all()
            and np.isfinite(w.max())):
        raise ValueError("Invalid means, squared offsets or weights")

    z = axis - m
    prior = softmax(w)
    post = softmax(w - w.max() - 0.5 * z**2)
    lower = prior @ ndtr(z)
    inside = post @ ncx2.cdf(radius2, dim, b)
    pa = 2 * min(0.5, lower, prior @ ndtr(-z))
    pr = 2 * min(0.5, inside, post @ ncx2.sf(radius2, dim, b))
    with np.errstate(divide="ignore"):
        p = chi2.sf(-2 * (np.log(pa) + np.log(pr)), 4)
    if not np.isfinite([lower, inside, pa, pr, p]).all():
        raise ArithmeticError("Tail calculation failed")
    return Check(lower, inside, pa, pr, p)
