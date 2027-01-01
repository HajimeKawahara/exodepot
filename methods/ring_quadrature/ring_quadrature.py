"""Paired longitude contrasts on sampled rings."""

import numpy as np


def ring_quadrature(labels, phi, curve):
    """Return orthonormal rows for a profile and its phase control on each ring."""
    labels = np.asarray(labels)
    phi, v = np.asarray(phi, float), np.asarray(curve, float)
    if (phi.ndim != 1 or not phi.size or labels.shape != phi.shape or
            v.ndim != 1 or not v.size or v.size % 2 or
            not np.isfinite(phi).all() or not np.isfinite(v).all()):
        raise ValueError("Expected labels, angles and finite cosine/sine pairs.")
    m = np.arange(1, v.size//2+1)
    z = np.exp(1j * phi[:, None] * m) @ (v[::2] - 1j*v[1::2])
    rings, index = np.unique(labels, return_inverse=True)
    rows = np.zeros((2, len(rings), len(phi)))
    for i in range(len(rings)):
        mask = index == i
        w = z[mask] - z[mask].mean()
        x = np.column_stack((w.real, w.imag))
        tol = np.finfo(float).eps * len(w)**1.5 * np.linalg.norm(v, 1)
        if len(w) < 3 or np.linalg.svd(x, compute_uv=False)[-1] <= tol:
            raise ValueError("Unresolved profile or control on a ring.")
        q, r = np.linalg.qr(x)
        rows[:, i][:, mask] = (q * np.sign(np.diag(r))).T
    return rows[0], rows[1]
