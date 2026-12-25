"""Profile a linear nuisance model with Euclidean bounds on coefficient groups."""

import numpy as np


def profile(gram, scores, radii, *, tol=1.e-7, maxiter=2000):
    """Bracket the maximum gain for each score array, ending in (groups, width).

    The Gram matrix uses group-major order. Supply one nonnegative radius
    per group. Check upper minus lower, especially for singular systems.
    """
    def real(a):
        if np.iscomplexobj(a):
            raise ValueError("Expected real inputs")
        a = np.asarray(a, dtype=float)
        if not np.isfinite(a).all():
            raise ValueError("Expected finite inputs")
        return a

    K, scores, r, tol = map(real, (gram, scores, radii, tol))
    if (scores.ndim < 2 or not scores.size or r.shape != scores.shape[-2:-1]
            or np.any(r < 0.) or tol.ndim or tol < 0.
            or not isinstance(maxiter, (int, np.integer)) or maxiter < 1):
        raise ValueError("Invalid dimensions or limits")
    shape = scores.shape
    n = shape[-2]*shape[-1]
    g = scores.reshape(-1, n)
    if K.shape != (n, n) or not np.allclose(K, K.T, atol=1.e-12, rtol=1.e-12):
        raise ValueError("Expected a symmetric Gram matrix")
    K = .5*(K+K.T)
    eig = np.linalg.eigvalsh(K)
    if eig[0] < -1.e-11*max(1., eig[-1]):
        raise ValueError("Indefinite Gram matrix")
    curvature = 4.*max(0., -eig[0])*(r@r)

    def rows(a):
        return a.reshape(-1, *shape[-2:])

    x = y = best = np.zeros_like(g)
    lo, hi = np.zeros(len(g)), np.full(len(g), np.inf)
    grad = g
    for i in range(1, maxiter+1):
        # On a flat objective take the support point of the linear term.
        a = rows(y+grad/eig[-1] if eig[-1] > 0. else grad)
        norms = np.linalg.norm(a, axis=-1)
        mask = norms > (r if eig[-1] > 0. else 0.)
        scale = np.divide(r, norms, out=np.ones_like(norms), where=mask)
        u = (a*scale[..., None]).reshape(g.shape)
        residual = g-u@K
        gain = np.sum(u*(g+residual), axis=1)
        support = np.linalg.norm(rows(residual), axis=-1)@r
        gap = 2.*(support-np.sum(u*residual, axis=1))+curvature
        best = np.where((gain > lo)[:, None], u, best)
        lo = np.maximum(lo, gain)
        hi = np.maximum(lo, np.minimum(hi, gain+gap))
        if np.all(hi-lo <= tol):
            break
        restart = np.sum((y-u)*(u-x), axis=1) > 0.
        y = u+np.where(restart, 0., (i-1.)/(i+2.))[:, None]*(u-x)
        x = u
        grad = g-y@K
    if not np.isfinite(hi).all():
        raise FloatingPointError("Rescale the input")
    return dict(weights=best.reshape(shape), lower=lo.reshape(shape[:-2]),
                upper=hi.reshape(shape[:-2]), iterations=i)
