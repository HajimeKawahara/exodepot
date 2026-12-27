"""Reconstruct angular intensities from separate flux contributions."""

import numpy as np


def quadratic_ray_weights(mu, weights, target):
    """Map contributions 2 mu_i w_i I_i to fitted I at new ray cosines."""
    mu, weights, target = (np.asarray(x, dtype=float) for x in (mu, weights, target))
    if mu.ndim != 1 or weights.shape != mu.shape or np.unique(mu).size < 3:
        raise ValueError("Need at least three distinct outgoing nodes and matching weights")
    if not all(np.all(np.isfinite(x)) for x in (mu, weights, target)):
        raise ValueError("Ray cosines and weights must be finite")
    if np.any(weights <= 0) or np.any((mu <= 0) | (mu > 1)) or np.any((target < 0) | (target > 1)):
        raise ValueError("Expected positive weights, nodes in (0, 1] and targets in [0, 1]")

    def design(u):
        q = 1 - u
        return np.stack((np.ones_like(q), q, q**2), axis=-1)

    root = np.sqrt(2 * mu * weights)
    coef, _, rank, _ = np.linalg.lstsq(design(mu)*root[:, None], np.diag(1/root), rcond=None)
    if rank < 3:
        raise ValueError("Unresolved quadratic basis at these nodes")
    return design(target) @ coef
