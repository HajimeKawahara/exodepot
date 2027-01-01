"""Fix one linear contrast of a field in whitened coordinates."""

import numpy as np
from scipy.linalg import norm, null_space


def contrast_slice(root, contrast, span=None, *, value=0.):
    """Return z0, U for contrast @ root @ (z0 + U @ x) = value.

    The optional span has orthonormal columns in the input space of root.
    The returned coordinates satisfy ||z0 + U x||² = ||z0||² + ||x||².
    """
    f, c = np.asarray(root, float), np.asarray(contrast, float)
    if f.ndim != 2 or not f.size or c.shape != (f.shape[0],):
        raise ValueError("Expected a matrix and one contrast weight per field element.")
    if not np.isfinite(f).all() or not np.isfinite(c).all() or np.ndim(value) or not np.isfinite(value):
        raise ValueError("Expected finite arrays and a finite scalar value.")
    row = c @ f
    if span is not None:
        span = np.asarray(span, float)
        if (span.ndim != 2 or span.shape[0] != f.shape[1] or not span.size
                or not np.allclose(span.T @ span, np.eye(span.shape[1]), rtol=0., atol=1e-12)):
            raise ValueError("Expected orthonormal columns in whitened coordinates.")
        row = row @ span
    scale = norm(row)
    if scale <= np.finfo(float).eps * max(f.shape) * norm(c) * norm(f):
        raise ValueError("The contrast is unresolved in the supplied space.")
    center = (value / scale) * (row / scale)
    axes = null_space(row[None])
    if span is None:
        return center, axes
    return span @ center, span @ axes
