"""Prescribe complex incident moments while minimizing a positive energy."""
import numpy as np
from scipy.linalg.lapack import zgglse


def launch(samples, response, target, *, rtol=1e-11):
    """Minimize ||samples @ f||² subject to response @ f == target.

    Columns are incident modes. Weight each field sample by the square
    root of its energy coefficient and integration measure before calling.
    The sample columns and constraint rows must be linearly independent.
    """
    w, h, y = (np.asarray(x, complex) for x in (samples, response, target))
    if w.ndim != 2 or h.ndim != 2 or w.shape[1] != h.shape[1]:
        raise ValueError("need two matrices on the same modes")
    m, n = w.shape
    k = len(h)
    if not 0 < k <= n <= m or y.shape != (k,):
        raise ValueError("invalid dimensions for moments, modes or samples")
    if not 0 < rtol < 1 or not all(np.isfinite(x).all() for x in (w, h, y)):
        raise ValueError("need finite data and a relative tolerance in (0, 1)")

    # Equilibrate arbitrary eigenvector units and moment units separately.
    a = np.linalg.norm(w, axis=0)
    if np.any(a == 0) or not np.isfinite(a).all():
        raise ValueError("invalid energy scale")
    w, h = w / a, h / a
    b = np.linalg.norm(h, axis=1)
    if np.any(b == 0) or not np.isfinite(b).all():
        raise ValueError("invalid moment scale")
    h, y = h / b[:, None], y / b
    for x in (w, h):
        s = np.linalg.svd(x, compute_uv=False)
        if s[-1] <= rtol * s[0]:
            raise ValueError("rank loss in the scaled mode or moment basis")

    *_, z, status = zgglse(w, h, np.zeros(m, complex), y)
    if status or not np.isfinite(z).all():
        raise ArithmeticError("complex constrained solve failed")
    if np.linalg.norm(h @ z - y) > rtol * (np.linalg.norm(y) + np.linalg.norm(z)):
        raise ArithmeticError("moment residual exceeds tolerance")
    return z / a
