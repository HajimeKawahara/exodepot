"""Bracket a linear diagnostic of box-bounded least squares fits."""

import numpy as np
from scipy.optimize import lsq_linear, minimize


def minimum(design, data, weights, lower, upper, max_error):
    """Return a lower bound, feasible cost and witness for a whitened fit.

    Minimize weights @ x subject to lower <= x <= upper and
    sum((data - design @ x)**2) <= max_error. Use finite bounds with
    positive widths and supply a positive residual allowance.
    """
    args = design, data, weights, lower, upper, max_error
    if any(np.iscomplexobj(a) for a in args):
        raise ValueError("Expected real numbers.")
    A, y, c, left, right, budget = (np.asarray(a, float) for a in args)
    if (A.ndim != 2 or not A.size or y.shape != A.shape[:1] or c.shape != A.shape[1:]
            or budget.ndim or budget <= 0. or any(not np.all(np.isfinite(a)) for a in args)):
        raise ValueError("Invalid data shapes, nonfinite inputs or nonpositive budget.")
    l, u = np.broadcast_to(left, c.shape), np.broadcast_to(right, c.shape)
    if np.any(u <= l):
        raise ValueError("Remove fixed columns and supply positive box widths.")

    def error(x):
        e = y-A@x
        return e@e

    corner = np.where(c >= 0., l, u)
    if error(corner) <= budget:
        return c@corner, c@corner, corner
    ref = lsq_linear(A, y, bounds=(l, u), method="bvls", tol=1.e-12).x.clip(l, u)
    if error(ref) > budget:
        raise ValueError("No feasible reference found at this precision.")
    H = A.T @ A
    b = A.T @ y
    offset = budget-y@y
    weight = c / max(1., np.max(abs(c)))
    opt = minimize(lambda x: (weight@x, weight), ref, jac=True, method="SLSQP",
                   bounds=list(zip(l, u)), options={"ftol": 1.e-12, "maxiter": 500},
                   constraints={"type": "ineq", "fun": lambda x: offset+(2.*b-H@x)@x,
                                "jac": lambda x: 2.*(b-H@x)})
    x = opt.x.clip(l, u)
    if not np.all(np.isfinite(x)):
        x = ref
    # Restore feasibility on the segment to the boxed least squares fit.
    if error(x) > budget:
        bad, x = x, ref
        for _ in range(55):
            mid = (.5*(x+bad)).clip(l, u)
            if error(mid) <= budget:
                x = mid
            else:
                bad = mid

    # For a nonnegative multiplier the tangent is minimized at a corner.
    # The piecewise linear dual has breakpoints where a cost changes sign.
    g = 2.*(A.T @ (y-A@x))
    price = c[g != 0.]/g[g != 0.]
    trial = np.r_[0., price[np.isfinite(price) & (price > 0.)]]
    slope = c-trial[:, None]*g
    end = np.where(slope >= 0., l, u)
    floor = c@x + trial*(error(x)-budget) + (slope*(end-x)).sum(axis=1)
    return np.max(floor), c@x, x
