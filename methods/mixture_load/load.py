"""Minimum resource load for a signed response from independent mixtures."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csc_matrix, hstack, vstack


def minimum_load(response, flux, cost, target, *, mean=False):
    """Minimize peak (or mean) load at a required total response.

    Each row of response is an independent experiment. Columns are
    components. Each row of nonnegative weights has sum at most one
    and dot product with flux at most one. Its load is weights @ cost.

    Return the optimal load, a dual lower bound and the weight matrix.
    The bound is numerical. Use well-scaled inputs and check tolerances.
    """
    values = (response, flux, cost, target)
    if any(np.iscomplexobj(x) for x in values):
        raise ValueError("Inputs must be real")
    v, f, h, t = (np.asarray(x, dtype=float) for x in values)
    if (v.ndim != 2 or not v.size or f.shape != v.shape[1:] or h.shape != f.shape
            or t.ndim or not all(np.isfinite(x).all() for x in (v, f, h, t))
            or min(f.min(), h.min()) < 0):
        raise ValueError("Need finite responses, nonnegative fluxes and costs, and a scalar target")
    n, k = v.shape
    if t <= 0:
        return 0., 0., np.zeros_like(v)

    # For peak load restrict each local cost by a common variable.
    use = np.vstack((np.ones(k), f)) if mean else np.vstack((np.ones(k), f, h))
    local = block_diag([use] * n, format="csc")
    rhs = np.ones(n * len(use))
    c = np.tile(h, n) / n
    if not mean:
        rhs[2::3] = 0.
        local = hstack([local, csc_matrix((rhs - 1.)[:, None])])
        c = np.r_[np.zeros(v.size), 1.]
    a = vstack([local, csc_matrix(-np.pad(v.ravel(), (0, len(c) - v.size))[None])], format="csc")
    b = np.r_[rhs, -t]
    result = linprog(c, A_ub=a, b_ub=b, bounds=(0, None), method="highs")
    if result.status == 2:
        raise ValueError("Target infeasible at solver tolerance")
    if not result.success:
        raise ArithmeticError(result.message)
    # Repair dual prices. For a peak, the sum of local load prices is at
    # most one. Every remaining column deficit can be covered by raising
    # the price of the unit weight budget in that row.
    mu = np.maximum(0., -result.ineqlin.marginals)
    prices = mu[:-1].reshape(n, -1)
    if not mean:
        prices[:, 2] /= max(1., prices[:, 2].sum())
    deficit = (-a.T @ mu - c)[:v.size].reshape(n, k)
    prices[:, 0] += np.maximum(0., deficit.max(axis=1))
    lower = max(0., float(-mu @ b))
    w = result.x[:v.size].reshape(n, k)
    load = float(np.mean(w @ h) if mean else np.max(w @ h))
    if (np.min(w) < -1e-7 or (a @ result.x - b).max() > 2e-7
            or (-a.T @ mu - c).max() > 1e-10
            or not np.isfinite([load, lower]).all()
            or abs(load - lower) > 5e-7 * (1. + load)):
        raise ArithmeticError("Check scaling and primal or dual residuals")
    return load, lower, w
