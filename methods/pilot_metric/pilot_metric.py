"""Check a fixed HMC mass at a collection of local precision matrices."""

import numpy as np


def pilot_metric(precisions, weights=None):
    """Return an inverse mass and local eigenvalues for each input point.

    Supply n real positive definite p-by-p precisions in the same
    coordinates. Nonnegative weights define the mass by a weighted
    average. A point with zero weight is still tested.
    """
    f = np.asarray(precisions)
    if (f.ndim != 3 or f.shape[1] != f.shape[2] or f.size == 0
            or f.dtype.kind not in "fiu" or not np.isfinite(f).all()):
        raise ValueError("Expected a finite real (n, p, p) array")
    f = f.astype(float, copy=False)
    if not np.allclose(f, f.swapaxes(1, 2), rtol=1e-11, atol=0.):
        raise ValueError("Asymmetric precision")
    f = f/2 + f.swapaxes(1, 2)/2
    w = np.ones(len(f)) if weights is None else np.asarray(weights)
    if (w.shape != (len(f),) or w.dtype.kind not in "fiu" or not np.isfinite(w).all()
            or w.min() < 0 or w.max() <= 0):
        raise ValueError("Expected nonnegative weights with positive sum")
    w = w.astype(float)/w.max()
    mass = np.einsum("i,ijk->jk", w/w.sum(), f)
    lower = np.linalg.cholesky(mass)
    white = np.linalg.solve(lower, np.eye(len(mass)))
    values = np.linalg.eigvalsh(white @ f @ white.T)
    inv = white.T @ white
    if not np.isfinite(inv).all() or not np.isfinite(values).all() or values.min() <= 0.:
        raise np.linalg.LinAlgError("Nonpositive or unresolved curvature")
    return inv, values
