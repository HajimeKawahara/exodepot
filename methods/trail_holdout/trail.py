"""Fit row and column trends with moving gaps in an otherwise complete array."""
import numpy as np
from scipy.linalg import null_space, orth


def _basis(x, n):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[0] != n or not np.isfinite(x).all():
        raise ValueError("Expected a finite design with matching rows.")
    return orth(x)


def holdout(y, left, right, held, *, rtol=1e-10):
    """Return residuals everywhere, held Gram matrix and log precision determinant.

    y has shape (channels, time, pixel). Each channel represents data or a
    fixed response in whitened units. Fit left @ A + B @ right.T on ~held.
    The same Boolean held mask applies to all channels. Reject deletions
    that destroy estimability. See README for costs and interpretation.
    """
    z = np.asarray(y, float)
    h = np.asarray(held)
    if (z.ndim != 3 or not z.size or not np.isfinite(z).all()
            or h.shape != z.shape[1:] or h.dtype != bool or not 0 < rtol < 1):
        raise ValueError("Check the channel cube, Boolean mask and tolerance.")
    c, n, p = z.shape
    u, v = _basis(left, n), _basis(right, p)
    if not 0 < u.shape[1] < n or not 0 < v.shape[1] < p:
        raise ValueError("Both designs need nonzero rank and a complement.")
    w = (~h).astype(float)
    # Eliminate each pixel's free temporal coefficients on the retained rows.
    f = w.T[:, :, None] * u
    a = f.swapaxes(1, 2) @ f
    s = np.linalg.eigvalsh(a)
    if s.min() <= rtol:
        raise ValueError("Insufficient temporal support at a pixel.")
    k = np.linalg.solve(a, f.swapaxes(1, 2))

    def remove(x):
        return x - (u @ (k @ x.T)).T

    # The overlap of the two trend spaces is spanned by u on the time axis.
    # Restrict the row coefficients to its complement to fix this freedom.
    q = null_space(u.T)
    d = v.shape[1]
    lhs = np.empty((d, q.shape[1], d, q.shape[1]))
    for i in range(d):
        for j in range(i + 1):
            weight = v[:, i] * v[:, j]
            loss = (f * weight[:, None, None]).transpose(1, 0, 2).reshape(n, -1) @ k.reshape(-1, n)
            block = q.T @ (np.diag(w @ weight) - loss) @ q
            lhs[i, :, j] = lhs[j, :, i] = block
    m = lhs.reshape(d * q.shape[1], -1)
    m = (m + m.T) * .5
    t = np.linalg.eigvalsh(m)
    if t[0] <= rtol:
        raise ValueError("Deletion loses a trend or makes it ill-conditioned.")
    rhs = (v.T @ (remove(z) * w).swapaxes(1, 2) @ q).reshape(c, -1)
    beta = np.linalg.solve(m, rhs.T).T.reshape(c, d, -1)
    error = remove(z - q @ beta.swapaxes(1, 2) @ v.T)
    # In the full array the residual precision is the two-sided projection.
    r = z - u @ (u.T @ z)
    r -= (r @ v) @ v.T
    g = error[:, h] @ r[:, h].T
    # Full design is orthonormal. The determinant lemma gives the log
    # determinant of the held precision from the retained normal equations.
    return error, (g + g.T) * .5, float(np.log(s).sum() + np.log(t).sum())
