"""Select one bounded component split using projected and feasible gains."""

import jax
import numpy as np
from scipy.optimize import lsq_linear
from orthramp import evaluate_amplitude, orthramp


def best_split(data, baseline, fragments, parent, lower, upper):
    """Split A[:,k] into A[:,k]-B[:,j] and B[:,j] with k = parent[j].

    Use whitened columns. Both children inherit the parent's box. Return
    winner index, its coefficients (fragment last), gains, upper bounds
    and predictions before enforcing all bounds. NaN gains mark skips.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Enable float64 before calling best_split.")
    arrays = data, baseline, fragments, parent, lower, upper
    if any(np.iscomplexobj(a) or not np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("Inputs must be real and finite.")
    y, A, B = (np.asarray(z, float) for z in arrays[:3])
    k = np.asarray(parent)
    if (A.ndim != 2 or not A.size or y.shape != A.shape[:1] or B.ndim != 2
            or not B.size or B.shape[0] != y.size or k.shape != B.shape[1:]
            or not np.issubdtype(k.dtype, np.integer) or np.any((k < 0) | (k >= A.shape[1]))):
        raise ValueError("Expected designs on a common data grid and valid parent labels.")
    l, h = (np.broadcast_to(np.asarray(a, float), A.shape[1:]) for a in arrays[4:])
    if np.any(l >= h):
        raise ValueError("Each coordinate needs a box of positive width.")

    guard = 1.e-10*max(1., y@y)

    def fit(D, a, b):
        x = lsq_linear(D, y, bounds=(a, b), method="bvls", tol=1.e-12).x.clip(a, b)
        r = y-D@x
        slope = D.T@r
        gap = 2.*(np.maximum(a*slope, b*slope)-x*slope).sum()
        if not np.isfinite(gap) or gap > guard:
            raise ArithmeticError("Unresolved bounded fit. Check column scales.")
        return x, r, gap

    _, residual, _ = fit(A, l, h)
    base = residual@residual
    stats = orthramp(residual, A, B, np.ones_like(y))
    bound = h[k]-l[k]
    pred = evaluate_amplitude(stats["score"], stats["q"], lower=-bound, upper=bound)
    jump = np.nan_to_num(np.array(pred["a_bounded"]), nan=0.)
    projected = np.asarray(stats["normal_residual"])[:, None] - stats["normal_responses"]*jump
    probe = np.asarray(projected)
    parent_cost = (A.T@probe).T
    part = np.sum(B*probe, axis=0)
    parent_cost[np.arange(len(k)), k] -= part
    slope = np.column_stack((parent_cost, part))
    low = np.column_stack((np.broadcast_to(l, parent_cost.shape), l[k]))
    high = np.column_stack((np.broadcast_to(h, parent_cost.shape), h[k]))
    # Each probe gives a dual lower bound on the split residual, even
    # if the baseline is saturated or its columns are rank deficient.
    cost = np.maximum(low*slope, high*slope).sum(axis=1)
    uncertainty = base-2.*(probe.T@y-cost)+np.sum(probe**2, axis=0)
    if not np.all(np.isfinite(uncertainty)) or np.min(uncertainty) < -guard:
        raise ArithmeticError("Failed to bound split gains. Check input scales.")
    ceiling = np.clip(uncertainty, 0., base)
    gains = np.full(len(k), np.nan)
    best = -np.inf
    for j in np.argsort(-ceiling, kind="stable"):
        if ceiling[j]+guard < best:
            break
        D = np.column_stack((A, B[:, j]))
        D[:, k[j]] -= B[:, j]
        x, r, gap = fit(D, low[j], high[j])
        gains[j] = base-r@r
        if gains[j] > ceiling[j]+guard:
            raise ArithmeticError("Check conditioning and floating point scales.")
        ceiling[j] = max(gains[j], min(ceiling[j], gains[j]+gap))
        if gains[j] > best:
            winner, solution, best = int(j), x, gains[j]
    return winner, solution, gains, ceiling, np.asarray(pred["gain_bounded"])
