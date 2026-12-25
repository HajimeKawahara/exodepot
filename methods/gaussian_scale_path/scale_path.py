"""Integrate a block of Gaussian nuisance modes over a grid of prior scales."""
import numpy as np


def scale_path(gram, keep, scales):
    """Return marginalized Grams and covariance log determinants in scale order.

    The input is [A B].T @ [A B] after whitening. Keep the first columns A.
    The remaining columns B have independent zero-mean Gaussian coefficients
    with a common standard deviation from the supplied one-dimensional grid.
    """
    g, s = np.asarray(gram, float), np.asarray(scales, float)
    if g.ndim != 2 or g.shape[0] != g.shape[1] or not np.isfinite(g).all():
        raise ValueError("need a finite square Gram matrix")
    if not isinstance(keep, (int, np.integer)) or not 0 < keep < len(g):
        raise ValueError("both column blocks must be nonempty")
    if s.ndim != 1 or not s.size or not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError("need a vector of finite nonnegative standard deviations")
    tol = 128 * len(g) * np.finfo(float).eps * np.max(np.abs(g))
    if np.max(np.abs(g - g.T)) > tol:
        raise ValueError("asymmetric Gram matrix")
    g = (g + g.T) / 2
    if np.linalg.eigvalsh(g)[0] < -tol:
        raise ValueError("indefinite Gram matrix")

    # Woodbury and the matrix determinant lemma share the same eigensystem.
    d, u = np.linalg.eigh(g[keep:, keep:])
    z = g[:keep, keep:] @ u
    with np.errstate(over="raise", invalid="raise"):
        var = s[:, None]**2
        change = var * np.maximum(d, 0)
        weights = var / (1 + change)
        out = g[:keep, :keep] - (z[None] * weights[:, None]) @ z.T
        volume = np.log1p(change).sum(axis=1)
    return (out + out.swapaxes(1, 2)) / 2, volume
