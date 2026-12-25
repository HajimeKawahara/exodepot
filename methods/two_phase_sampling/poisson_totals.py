"""Subsample a fixed table of expensive nonnegative contributions."""

import numpy as np
from scipy.special import logsumexp


def inclusion(score, expected, defensive=0.05):
    """Independent inclusion probabilities with a uniform score component."""
    s = np.asarray(score, float)
    if s.ndim != 1 or not s.size or not np.isfinite(s).all() or s.min() < 0 or s.max() == 0:
        raise ValueError("supply nonnegative finite scores with some positive mass")
    if not 0 < expected <= len(s) or not 0 < defensive <= 1:
        raise ValueError("check expected count and uniform fraction")
    if expected == len(s):
        return np.ones_like(s)
    s = s / s.max()
    s = (1 - defensive) * s / s.sum() + defensive / len(s)
    # Solve sum(min(1, c*s)) = expected, fixing certain rows first.
    p = np.ones_like(s)
    free = np.ones(len(s), bool)
    while free.any():
        need = expected - np.count_nonzero(~free)
        p[free] = np.minimum(1., need * (s[free] / s[free].sum()))
        if np.all(p[free] < 1.):
            break
        free = p < 1.
    if p.min() <= 0 or not np.isclose(p.sum(), expected, rtol=1e-12, atol=0):
        raise ArithmeticError("unrepresentable inclusion probabilities")
    return p


def estimate(log_mass, probability):
    """Return corrected log contributions and relative covariance on selected rows."""
    m = np.asarray(log_mass, float)
    p = np.asarray(probability, float)
    if m.ndim != 2 or not m.size or p.shape != (len(m),) or not ((p > 0) & (p <= 1)).all():
        raise ValueError("check selected masses and probabilities")
    corrected = m - np.log(p[:, None])
    z = logsumexp(corrected, axis=0)
    if not np.isfinite(z).all():
        raise ValueError("each sampled total must be positive and finite for normalization")
    weights = np.exp(corrected - z)
    return corrected, weights.T @ ((1 - p[:, None]) * weights)
