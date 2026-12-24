"""Choose a common bounded change by its worst improvement in squared residual."""
import numpy as np
from scipy.optimize import linprog, minimize


def maximize(cases, lower, upper, limits=None):
    """Maximize min_i (2 e_i.T X_i x - ||X_i x||^2) over a box and A x <= 1.

    cases contains whitened (e, X) pairs with the same column definitions.
    The finite box must contain zero. Return x, gains and a numerical
    upper bound on the optimum. Always inspect the gap.
    """
    lo, hi = np.asarray(lower), np.asarray(upper)
    if lo.ndim != 1 or not lo.size or lo.shape != hi.shape:
        raise ValueError("Expected two nonempty vectors of bounds")
    n = lo.size
    A = np.empty((0, n)) if limits is None else np.asarray(limits)
    if (A.ndim != 2 or A.shape[1] != n or
            any(np.iscomplexobj(v) or not np.isfinite(v).all() for v in (lo, hi, A))
            or np.any(lo > 0.) or np.any(hi < 0.)):
        raise ValueError("Expected real constraints with zero feasible")
    scale = np.maximum(-lo.astype(float), hi)
    scale = np.where(scale > 0., scale, 1.)
    lo, hi, A = lo/scale, hi/scale, A*scale
    pairs = []
    for e, X in cases:
        e, X = np.asarray(e), np.asarray(X)
        if (e.ndim != 1 or not e.size or X.shape != (e.size, n) or
                any(np.iscomplexobj(v) or not np.isfinite(v).all() for v in (e, X))):
            raise ValueError("Expected real residuals and response matrices")
        X = X*scale
        pairs.append((e@X, X.T@X))
    if not pairs:
        raise ValueError("Expected at least one case")
    s, Q = map(np.stack, zip(*pairs))
    u = max(1., abs(s).max())
    m = len(s)
    obj = np.r_[np.zeros(n), -1.]
    def gains(x):
        return (2.*s-Q@x)@x

    def grad(x):
        return 2.*(s-Q@x)

    def slack(x):
        return np.r_[gains(x[:-1])/u-x[-1], 1.-A@x[:-1]]

    def jac(x):
        return np.block([[grad(x[:-1])/u, -np.ones((m, 1))],
                         [-A, np.zeros((len(A), 1))]])

    box = list(zip(lo, hi))+[(None, None)]
    res = minimize(lambda z: -z[-1], np.zeros(n+1), jac=lambda z: obj, bounds=box,
                   constraints=dict(type='ineq', fun=slack, jac=jac), method='SLSQP',
                   options=dict(ftol=1.e-12, maxiter=400))
    x = np.clip(res.x[:-1], lo, hi)
    x /= np.max(A@x, initial=1.)
    if not np.isfinite(x).all() or min(gains(x)) < 0.:
        x = np.zeros(n)
    # A tangent bounds each concave gain from above. Any convex mixture of
    # tangents also bounds their minimum. Use LP duals to choose the mixture.
    g, B = gains(x), grad(x)
    offset = g-B@x
    r = linprog(obj, A_ub=-jac(np.r_[x, 0.]), b_ub=np.r_[offset/u, np.ones(len(A))],
                bounds=box, method='highs')
    if not r.success:
        raise RuntimeError(r.message)
    w = np.maximum(0., -r.ineqlin.marginals)
    p = w[:m]/sum(w[:m])
    t = w[m:]*u
    slope = p@B-t@A
    bound = p@offset+t.sum()+np.maximum(lo*slope, hi*slope).sum()
    return scale*x, g, bound
