"""Linear contrasts with distinct Euclidean bounds for nuisance groups."""

import clarabel as cl
import numpy as np
from scipy.sparse import bmat, csc_matrix, eye


def contrast(response, residual, variance, radii, z):
    """Return a correction in orthonormal residual coordinates and a margin bracket."""
    def real(x):
        if np.iscomplexobj(x):
            raise ValueError("Expected real inputs")
        x = np.asarray(x, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Expected finite inputs")
        return x

    d, Z, r, v, z = map(real, (response, residual, radii, variance, z))
    if (d.ndim != 2 or not d.size or Z.ndim != 2 or Z.shape[1] != d.size
            or r.shape != (len(d),) or np.any(r < 0.) or v.ndim or z.ndim
            or v <= 0. or z <= 0.):
        raise ValueError("Invalid dimensions or limits")
    g, width = d.shape
    n = len(Z)
    # Variables c, s, t. First cone s >= norm([sqrt(v), c]).
    # Each remaining cone has t_j >= norm(d_j - Z_j.T @ c).
    first = csc_matrix(([-1.], ([0], [0])), shape=(2, 1))
    heads = np.arange(g)*(width+1)
    tails = (heads[:, None]+np.arange(1, width+1)).ravel()
    rows = csc_matrix((np.ones(d.size), (tails, np.arange(d.size))),
                      shape=(g+d.size, d.size))
    units = csc_matrix((-np.ones(g), (heads, np.arange(g))), shape=(g+d.size, g))
    A = bmat([[None, first, None], [-eye(n), None, None],
              [rows@csc_matrix(Z.T), None, units]], format="csc")
    b = np.r_[0., np.sqrt(v), np.zeros(n), rows@d.ravel()]
    q = np.r_[np.zeros(n), z, r]
    cones = [cl.SecondOrderConeT(n+2)]+[cl.SecondOrderConeT(width+1) for _ in r]
    settings = cl.DefaultSettings()
    settings.verbose = False
    settings.tol_feas = settings.tol_gap_abs = settings.tol_gap_rel = 1.e-10
    result = cl.DefaultSolver(csc_matrix((len(q), len(q))), q, A, b, cones, settings).solve()
    c = real(result.x)[:n]
    p = -real(result.z)[n+2+tails].reshape(d.shape)
    # Every c is feasible after recomputing the epigraph. Repair the dual
    # group limits and total residual norm before evaluating its objective.
    scale = np.maximum(r, np.linalg.norm(p, axis=1))
    p *= np.divide(r, scale, out=np.zeros_like(r), where=scale > 0.)[:, None]
    p /= max(1., np.linalg.norm(Z@p.ravel())/z)
    norm = np.linalg.norm(Z@p.ravel())
    lower = np.sum(d*p)+np.sqrt(v*max(0., z*z-norm*norm))
    if lower < z*np.sqrt(v):
        p.fill(0.)
        lower = z*np.sqrt(v)
    error = np.hypot(np.sqrt(v), np.linalg.norm(c))
    bias = r@np.linalg.norm(d-(c@Z).reshape(d.shape), axis=1)
    return dict(correction=c, dual=p, error=error, bias=bias, upper=z*error+bias,
                lower=lower, status=str(result.status))
