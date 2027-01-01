"""Scan longitude profiles on unrestricted maps with signed amplitudes per ring."""

import numpy as np


def ring_power(labels, basis, maps, curves):
    """Return captured sums of squares (ring, curve) and totals (ring,) in sorted label order."""
    labels = np.asarray(labels)
    b, y, v = (np.asarray(a, float) for a in (basis, maps, curves))
    if any(a.ndim != 2 or not a.size or not np.isfinite(a).all() for a in (b, y, v)):
        raise ValueError("Expected nonempty finite matrices.")
    if labels.shape != (len(b),) or y.shape[1] != len(b) or v.shape[1] != b.shape[1]:
        raise ValueError("Check pixel and basis dimensions.")
    rings, index = np.unique(labels, return_inverse=True)
    power = np.empty((len(rings), len(v)))
    total = np.empty(len(rings))
    for i in range(len(rings)):
        x, z = b[index == i], y[:, index == i]
        tol = np.finfo(float).eps * max(x.shape) * np.linalg.norm(x)
        x, z = x - x[0], z - z[:, :1]
        x -= x.mean(axis=0)
        z -= z.mean(axis=1, keepdims=True)
        total[i] = np.sum(z**2)
        size = np.linalg.norm(v @ x.T, axis=1)
        if np.any(size <= tol * np.linalg.norm(v, axis=1)):
            raise ValueError("A candidate is constant or unresolved on a ring.")
        # QR preserves every norm ||(z @ x) v|| without a map-by-curve array.
        r = np.linalg.qr(z @ x, mode="r")
        power[i] = np.sum(((v @ r.T) / size[:, None])**2, axis=1)
    return power, total
