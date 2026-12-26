"""Measure support for one integral under another fixed sampling design."""

from typing import NamedTuple

import numpy as np
from scipy.special import logsumexp


class Coverage(NamedTuple):
    mass_fraction: float
    expected_draws: float
    log_outside_ratio: float
    mass_ess: float
    draws_ess: float


def _total(logs):
    z = logsumexp(logs)
    if z == -np.inf:
        return z, 0.0
    return z, float(np.exp(-logsumexp(2 * (logs - z))))


def compare(log_measure, log_target, log_density, log_reference, threshold=0.1):
    """Compare mass and expected counts where a single draw exceeds a threshold.

    Each vector is in donor row order. Supply donor quadrature log volumes,
    the target log integrand, and the recipient log *count* density per unit
    volume. The last two inputs are scalars, log reference integral and
    threshold in units of that integral. All logarithms are natural.
    """
    v, f, d = (np.asarray(a, float) for a in (log_measure, log_target, log_density))
    if v.ndim != 1 or not v.size or f.shape != v.shape or d.shape != v.shape:
        raise ValueError("expected three vectors of the same positive length")
    if any(np.isnan(a).any() or np.isposinf(a).any() for a in (v, f, d)):
        raise ValueError("only finite logs or negative infinity are supported")
    if np.ndim(log_reference) or not np.isfinite(log_reference):
        raise ValueError("expected one finite log reference integral")
    if np.ndim(threshold) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("expected a finite positive threshold")

    relative = f - log_reference
    rare = relative > d + np.log(threshold)
    mass = v + relative
    inside, mass_ess = _total(mass[rare])
    outside = logsumexp(mass[~rare])
    total = np.logaddexp(inside, outside)
    if not np.isfinite(total):
        raise ValueError("the donor needs positive target mass")
    count, draws_ess = _total(v[rare] + d[rare])
    with np.errstate(over="raise"):
        return Coverage(float(np.exp(inside - total)), float(np.exp(count)),
                        float(outside), mass_ess, draws_ess)
