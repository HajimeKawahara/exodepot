"""Principal components of a random field after subtracting fitted templates."""

import numpy as np


def residual_modes(design, root):
    """Return orthonormal residual modes and variances, largest variance first.

    A field with covariance root @ root.T is fitted by ordinary least
    squares on the columns of design. Each row represents one sample.
    """
    a, b = (np.asarray(x, dtype=float) for x in (design, root))
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0] or not b.size:
        raise ValueError("Expected matrices with the same nonempty sample axis")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite entries")
    n, d = a.shape
    if d and np.linalg.matrix_rank(a) != d:
        raise ValueError("Remove dependent templates first")
    null = np.linalg.qr(a, mode="complete")[0][:, d:]
    u, s, _ = np.linalg.svd(null.T @ b, full_matrices=False)
    keep = s > np.finfo(float).eps * max(n, b.shape[1]) * np.linalg.norm(b)
    return null @ u[:, keep], s[keep]**2
