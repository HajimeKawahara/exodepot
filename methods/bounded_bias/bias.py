"""Bias-aware linear contrasts with independent Euclidean bounds on nuisance groups."""
import numpy as np


def adjust(response, gram, variance, radius, z, *, tol=1.e-8, maxiter=1000):
    """Minimize z times standard error plus worst bias in a whitened linear model.

    response is the response of a minimum-variance contrast to nuisance
    columns, grouped by row. gram is the residual Gram matrix of those
    columns in row-major order after fitting the target design. Subtract
    the returned correction times the residual nuisance scores from the
    original estimate. See README for the construction and assumptions.
    """
    d, K = map(np.asarray, (response, gram))
    if (d.ndim != 2 or not d.size or K.shape != (d.size, d.size)
            or any(np.iscomplexobj(x) or not np.isfinite(x).all() for x in (d, K))
            or not np.isfinite([variance, radius, z, tol]).all()
            or variance <= 0. or z <= 0. or radius < 0. or tol < 0. or maxiter < 1):
        raise ValueError("Invalid dimensions, inputs or scales")
    shape = d.shape
    d = d.astype(float).ravel()
    K = K.astype(float, copy=False)
    scale = max(1., np.abs(K).max())
    if not np.allclose(K, K.T, atol=scale*1.e-12, rtol=1.e-12):
        raise ValueError("Expected a symmetric Gram matrix")
    K = .5*(K+K.T)
    np.linalg.cholesky(K+np.eye(len(d))*(1.e-11*scale))

    def dual(p):
        u = K@p
        a = z*z-p@u
        if a <= 0.:
            return None
        t = np.sqrt(variance/a)
        return d@p+np.sqrt(variance*a), d-t*u, t

    def project(p):
        q = p.reshape(shape)
        n = np.linalg.norm(q, axis=1)
        return (q/np.maximum(1., n[:, None]/radius)).ravel() if radius else np.zeros_like(p)

    p = y = np.zeros_like(d)
    best, lower = np.inf, z*np.sqrt(variance)
    step = z/(scale*np.sqrt(variance))
    for i in range(maxiter):
        data = dual(y)
        if data is None:
            y = p
            data = dual(y)
        value, grad, t = data
        u = t*y
        sd = z*t
        bias = radius*np.linalg.norm(grad.reshape(shape), axis=1).sum()
        if z*sd+bias < best:
            best = z*sd+bias
            result = dict(correction=u, error=sd, bias=bias, upper=best)
        if best-lower <= tol:
            break
        step *= 1.3
        for _ in range(80):
            q = project(y+step*grad)
            trial = dual(q)
            v = q-y
            if trial and trial[0] >= value+grad@v-.5*(v@v)/step-1.e-14*max(1., abs(value)):
                break
            step *= .5
        else:
            break
        # Only use projected points for the dual lower bound.
        lower = max(lower, trial[0])
        y = q+(q-p)*i/(i+3)
        p = q
    return dict(**result, lower=lower, iterations=i+1)
