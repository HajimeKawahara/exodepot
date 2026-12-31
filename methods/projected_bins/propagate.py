"""Noise of disjoint weighted sums after removing two fixed nuisance bases."""
from operator import index

import numpy as np
from scipy.sparse import csr_matrix


def _basis(a, n):
    x = np.asarray(a, float)
    if x.ndim != 2 or x.shape[0] != n or not np.isfinite(x).all():
        raise ValueError("expected a finite matrix with one row per coordinate")
    if not np.allclose(x.T @ x, np.eye(x.shape[1]), rtol=0, atol=1e-10):
        raise ValueError("columns must be orthonormal")
    return x


def covariance(labels, weights, left, right, size):
    """Return the covariance of binned sums of a projected white noise matrix.

    Samples with label -1 contribute no direct weight. They can still enter
    the projections. Weight arrays multiply the already whitened residuals.
    Use the same variance normalization as for the data and the projections.
    """
    n = index(size)
    ids = np.asarray(labels)
    if (n < 1 or ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < -1) or np.any(ids >= n)):
        raise ValueError("expected a 2D integer label array in [-1, size)")
    if any(np.iscomplexobj(a) for a in (weights, left, right)):
        raise ValueError("real weights and bases required")
    w = np.broadcast_to(np.asarray(weights, float), ids.shape)
    if not np.isfinite(w).all():
        raise ValueError("expected finite weights")
    nt, nx = ids.shape
    u = _basis(left, nt)
    v = _basis(right, nx)
    t, x = np.nonzero(ids >= 0)
    b = ids[t, x].astype(np.intp)
    wt = w[t, x]
    out = np.diag(np.bincount(b, weights=wt**2, minlength=n).astype(float))

    # Each row of W times the two-sided projector can be contracted
    # by inclusion-exclusion using only the two low-rank subspaces.
    def contract(i, j, rows, basis):
        mat = csr_matrix((wt, (b * rows + i, j)), shape=(n * rows, len(basis)))
        return (mat @ basis).reshape(n, rows * basis.shape[1])

    if u.shape[1]:
        col = contract(x, t, nx, u)
        out -= col @ col.T
    if v.shape[1]:
        row = contract(t, x, nt, v)
        out -= row @ row.T
        if u.shape[1]:
            both = (u.T @ row.reshape(n, nt, -1)).reshape(n, -1)
            out += both @ both.T
    return out
