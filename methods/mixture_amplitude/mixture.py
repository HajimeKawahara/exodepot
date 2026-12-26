"""One uniform signal amplitude shared across independent Gaussian mixtures."""

import numpy as np
from scipy.special import logsumexp, roots_legendre


def log_ratio(score, norm2, log_mass, lower=0., upper=1., *, order=48):
    """Return the amplitude-marginal log likelihood relative to amplitude zero.

    Inputs broadcast to (..., blocks, components). At amplitude a the component
    log contribution is log_mass + a*score - a**2*norm2/2. Include component
    prior weights and null likelihoods in log_mass. Check quadrature convergence
    by increasing order for the problem at hand.
    """
    inputs = score, norm2, log_mass
    if any(np.iscomplexobj(v) for v in (*inputs, lower, upper)):
        raise ValueError("expected real inputs")
    b, q, m = np.broadcast_arrays(*(np.asarray(v, float) for v in inputs))
    if b.ndim < 2 or not all(b.shape[-2:]):
        raise ValueError("expected nonempty block and component axes")
    if not (np.isfinite(b).all() and np.isfinite(q).all()) or np.any(q < 0):
        raise ValueError("expected finite scores and finite nonnegative squared norms")
    peak = m.max(axis=-1, keepdims=True)
    if not np.isfinite(peak).all():
        raise ValueError("each block needs a finite maximum log mass")
    if np.ndim(lower) or np.ndim(upper) or not -np.inf < lower < upper < np.inf:
        raise ValueError("expected finite increasing scalar bounds")
    if not isinstance(order, (int, np.integer)) or order < 1 or isinstance(order, bool):
        raise ValueError("order must be a positive integer")

    x, w = roots_legendre(order)
    a = ((1 - x) * (lower / 2) + (1 + x) * (upper / 2))[:, None, None]
    # Weight components within each block before multiplying blocks at the same a.
    m = m - peak
    m = m - logsumexp(m, axis=-1, keepdims=True)
    with np.errstate(over="raise", invalid="raise"):
        terms = m[..., None, :, :] + a * (b[..., None, :, :] - .5 * a * q[..., None, :, :])
        joint = logsumexp(terms, axis=-1).sum(axis=-1)
    return logsumexp(joint + np.log(w / 2), axis=-1)
