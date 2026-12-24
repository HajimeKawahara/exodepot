"""Bound the required sum of positive local balances at a fixed fit quality."""

import numpy as np
from scipy.optimize import minimize
from methods.box_diagnostic.extrema import minimum


def positive_sum(design, data, operator, offset, lower, upper, max_error):
    """Bracket min sum(max(operator @ x - offset, 0)) and return a witness.

    Require lower <= x <= upper and ||design @ x - data||^2 <= max_error.
    The input data and design should already be whitened together.
    """
    inputs = design, data, operator, offset, lower, upper, max_error
    if any(np.iscomplexobj(v) or not np.all(np.isfinite(v)) for v in inputs):
        raise ValueError("Inputs must be finite and real.")
    A, y, B, d, lo, hi, limit = (np.asarray(v, float) for v in inputs)
    if (B.ndim != 2 or not B.size or B.shape[:1] != d.shape
            or A.ndim != 2 or A.shape[1] != B.shape[1]):
        raise ValueError("Each balance needs one row and one offset.")
    m, n = B.shape
    _, _, ref = minimum(A, y, np.zeros(n), lo, hi, limit)
    l, u = (np.broadcast_to(v, (n,)) for v in (lo, hi))
    first = np.maximum(B@ref-d, 0.)
    if not first.any():
        return 0., 0., ref

    # One nonnegative auxiliary variable per local balance.
    C = np.column_stack((-B, np.eye(m)))
    cost = np.r_[np.zeros(n), np.ones(m)]

    def slack(w):
        r = y-A@w[:n]
        return limit-r@r

    def gradient(w):
        return np.r_[2.*(A.T@(y-A@w[:n])), np.zeros(m)]

    fit = minimize(
        lambda w: (cost@w, cost), np.r_[ref, first], method="SLSQP", jac=True,
        bounds=list(zip(l, u))+[(0., None)]*m,
        constraints=[dict(type="ineq", fun=lambda w: C@w+d, jac=lambda w: C),
                     dict(type="ineq", fun=slack, jac=gradient)],
        options=dict(maxiter=400, ftol=1.e-11),
    )
    x = fit.x[:n].clip(l, u)
    if not np.all(np.isfinite(x)):
        x = ref
    if slack(x) < 0.:
        bad, x = x, ref
        for _ in range(55):
            step = (.5*(bad+x)).clip(l, u)
            if slack(step) >= 0.:
                x = step
            else:
                bad = step
    value = np.maximum(B@x-d, 0.).sum()
    if value > first.sum():
        value, x = first.sum(), ref
    # Every choice of weights in [0,1] underestimates the positive sum.
    # Only the tightness depends on the optimizer's multipliers.
    weights = np.asarray(fit.multipliers[:m]).clip(0., 1.)
    if not np.all(np.isfinite(weights)):
        weights = (B@x > d).astype(float)
    floor, _, _ = minimum(A, y, B.T@weights, l, u, limit)
    return max(0., floor-weights@d), value, x
