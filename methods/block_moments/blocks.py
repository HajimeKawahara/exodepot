"""Second moments of squared block sums for correlated Gaussian scores."""

import numpy as np


def block_moments(scores, covariance, lengths, widths):
    """Return block energy, its Gaussian expectation and covariance across widths.

    The score vector is ordered in consecutive visits of the given lengths.
    Blocks restart at each visit. Average over all starting offsets and keep
    partial blocks at both ends. Supply the null covariance *after* fitting.
    """
    x = np.asarray(scores, float)
    c = np.asarray(covariance, float)
    if x.ndim != 1 or not x.size or c.shape != (x.size, x.size):
        raise ValueError("expected a score vector and matching square covariance")
    if not np.isfinite(x).all() or not np.isfinite(c).all():
        raise ValueError("scores and covariance must be finite")
    sizes, steps = np.asarray(lengths), np.asarray(widths)
    for v in sizes, steps:
        if v.ndim != 1 or not v.size or v.dtype.kind not in "iu" or np.any(v < 1):
            raise ValueError("lengths and widths must be positive integer vectors")
    if sum(map(int, sizes)) != len(x):
        raise ValueError("visit lengths must sum to the number of scores")
    tol = 1e-12 * np.max(np.abs(c))
    if np.max(np.abs(c - c.T)) > tol:
        raise ValueError("covariance must be symmetric")
    c = (c + c.T) * 0.5
    if np.linalg.eigvalsh(c)[0] < -tol:
        raise ValueError("covariance must be positive semidefinite")

    group = np.repeat(np.arange(len(sizes)), sizes.astype(int))
    same = group[:, None] == group
    lag = np.abs(np.subtract.outer(np.arange(len(x)), np.arange(len(x))))
    kernels = np.maximum(0.0, 1.0 - lag / steps[:, None, None]) * same
    kc = kernels @ c
    observed = (x @ kernels) @ x
    expected = np.trace(kc, axis1=1, axis2=2)
    spread = 2.0 * np.einsum("aij,bji->ab", kc, kc)
    return observed, expected, spread
