"""Compare two centered Gaussian priors on one fixed linear subspace."""

import numpy as np


def restricted_prior(draws, whitening):
    """Return log target/base densities and the prior-only ESS fraction.

    The base coefficients z have a unit normal prior. The target cost
    on that same space is ||whitening @ z||^2 / 2. A row of draws is z.
    """
    if np.iscomplexobj(draws) or np.iscomplexobj(whitening):
        raise ValueError("Use real coordinates.")
    z, a = np.asarray(draws, float), np.asarray(whitening, float)
    if (a.ndim != 2 or not a.size or z.ndim != 2 or z.shape[1] != a.shape[1]
            or not np.isfinite(a).all() or not np.isfinite(z).all()):
        raise ValueError("Expected finite matrices with the same number of columns.")
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    if len(s) != a.shape[1] or s[-1] <= s[0]*np.finfo(float).eps*max(a.shape):
        raise ValueError("The target must resolve every retained coordinate.")
    d = (s-1)*(s+1)
    log_ratio = np.log(s).sum() - .5*((z @ vt.T)**2 @ d)
    # Under the base prior the second moment exists iff 2 A.T A - I > 0.
    if np.any(2*d <= -1):
        return log_ratio, 0.
    log_fraction = (.5*np.log1p(2*d) - 2*np.log(s)).sum()
    return log_ratio, float(np.exp(min(0., log_fraction)))
