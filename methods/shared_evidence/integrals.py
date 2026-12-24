"""Log-space bookkeeping for separate integrals under a shared proposal."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class Estimate:
    log_z: np.ndarray
    log_weights: np.ndarray
    ess: np.ndarray
    peak: np.ndarray


def summarize(log_mass):
    """Reduce unnormalized log contributions, one draw per row."""
    raw = np.asarray(log_mass, float)
    if raw.ndim != 2 or not raw.size:
        raise ValueError("expected a nonempty draw by integral array")
    z = logsumexp(raw, axis=0)
    if not np.isfinite(z).all():
        raise ValueError("each integral needs finite, positive total mass")
    w = raw - z
    return Estimate(z, w, np.exp(-logsumexp(2 * w, axis=0)), np.exp(w.max(axis=0)))


def split(log_l, shifts, log_weights, log_z):
    """Recover individual integrals from the normalized mixture posterior.

    log_l contains original log likelihoods. The proposal likelihood is
    sum_j exp(log_l[j] + shifts[j]) with respect to the same normalized prior.
    """
    ll, s, w = (np.asarray(a, float) for a in (log_l, shifts, log_weights))
    if ll.ndim != 2 or s.shape != (ll.shape[1],) or w.shape != (len(ll),):
        raise ValueError("check likelihood columns, shifts and draw order")
    target = logsumexp(ll + s, axis=1)
    if not np.isfinite(target).all() or not np.isfinite(s).all():
        raise ValueError("expected finite proposal log likelihoods and shifts")
    if not np.isclose(logsumexp(w), 0.0, atol=1e-9):
        raise ValueError("expected normalized log weights")
    if np.ndim(log_z) != 0 or not np.isfinite(log_z):
        raise ValueError("expected a finite scalar proposal log evidence")
    return summarize((w + log_z - target)[:, None] + ll)
