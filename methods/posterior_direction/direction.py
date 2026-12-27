"""Delete one scalar direction using full Gaussian posterior components."""
from typing import NamedTuple

import numpy as np
from scipy.special import log_ndtr, logsumexp

from methods.shared_evidence.integrals import summarize


class Deleted(NamedTuple):
    error: float
    log_density: float
    log_two_sided: float
    log_weights: np.ndarray
    ess: float
    peak: float


def delete_direction(score, precision, log_weights=None):
    """Condition on every direction orthogonal to a fixed unit vector u.

    Supply u.T @ P @ (data - mean), u.T @ P @ u and optional log weights
    from the full posterior, one entry per component with precision matrix P.
    """
    b, a = (np.asarray(x, dtype=float) for x in (score, precision))
    if b.ndim != 1 or not b.size or b.shape != a.shape:
        raise ValueError("Expected two matching nonempty vectors")
    if not (np.isfinite(b).all() and np.isfinite(a).all() and (a > 0).all()):
        raise ValueError("Need finite scores and finite positive precisions")
    w = np.zeros_like(b) if log_weights is None else np.asarray(log_weights, dtype=float)
    if w.shape != b.shape or not np.isfinite(w.max()):
        raise ValueError("Invalid posterior weights")
    w = w - w.max()
    with np.errstate(over="ignore"):
        z = b / np.sqrt(a)
        error = b / a
        log_conditional = 0.5 * (np.log(a) - np.log(2 * np.pi) - z**2)
    if not (np.isfinite(log_conditional).all() and np.isfinite(error).all()):
        raise ValueError("Rescale the directional measurements")
    # Subtract the largest inverse log likelihood before adding small weights.
    origin = log_conditional[np.isfinite(w)].min()
    out = summarize((w - logsumexp(w) + (origin - log_conditional))[:, None])
    train = out.log_weights[:, 0]
    lower = logsumexp(train + log_ndtr(z))
    upper = logsumexp(train + log_ndtr(-z))
    log_tail = min(0.0, np.log(2.0) + min(lower, upper))
    return Deleted(np.exp(train) @ error, origin - out.log_z[0], log_tail,
                   train, out.ess[0], out.peak[0])
