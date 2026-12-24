"""Bound a nonnegative mixture by translated copies of its reference profile."""

from operator import index

import numpy as np
from scipy.optimize import linprog


def profile_envelope(reference, target, offsets, half_width):
    """Find nonnegative symmetric shift weights that dominate every target row.

    Inputs are matching (component, velocity) arrays on an odd uniform grid.
    Offsets are increasing nonnegative integers starting at zero. Each weight
    multiplies the average of the two shifts. Enforce the inequality for
    integer indices from -half_width to half_width relative to grid center.
    """
    a, b = np.asarray(reference, float), np.asarray(target, float)
    s = np.asarray(offsets)
    h = index(half_width)
    if a.ndim != 2 or a.shape != b.shape or not a.size or a.shape[1] % 2 != 1:
        raise ValueError("Expected matching nonempty matrices on an odd grid")
    if not np.all(np.isfinite(a) & np.isfinite(b) & (a >= 0)):
        raise ValueError("Expected finite profiles and nonnegative reference")
    if (
        s.ndim != 1
        or not s.size
        or s.dtype.kind not in "iu"
        or s[0] != 0
        or np.any(s[1:] <= s[:-1])
    ):
        raise ValueError("Offsets must be increasing integers starting at zero")
    mid = a.shape[1] // 2
    if h < 0 or int(s[-1]) > mid - h:
        raise ValueError("Supply enough padding for both shifts")
    s = s.astype(int)
    v = mid + np.arange(-h, h + 1)
    if np.any(a[:, v] <= 0):
        raise ValueError("Reference must be positive in the comparison window")

    # Drop trivial inequalities and scale each remaining one by its target.
    i, j = np.nonzero(b[:, v] > 0)
    if not i.size:
        return np.zeros(s.size)
    k = v[j, None]
    matrix = 0.5 * a[i[:, None], k - s] + 0.5 * a[i[:, None], k + s]
    with np.errstate(over="ignore"):
        matrix /= b[i, v[j], None]
    if np.min(matrix[:, 0]) <= 0:
        raise ArithmeticError("Rescale the profiles to avoid underflow")
    # Capping large coefficients can only tighten a nonnegative covering LP.
    np.minimum(matrix, 1e8, out=matrix)
    # Restrict to a few rows at a time. The final check uses all rows.
    # Pick the most violated row for each dominant shift. Similar wing
    # profiles often yield many nearly redundant constraints.
    group = matrix.argmax(axis=1)
    active = np.zeros(len(matrix), bool)
    weights = np.zeros(s.size)
    weights[0] = 0.5 / np.min(matrix[:, 0])
    for _ in range(60):
        fit = matrix @ weights
        worst = np.min(fit)
        if worst >= 1 - 1e-9:
            break
        low = np.ones(s.size)
        np.minimum.at(low, group, fit)
        active |= (fit == low[group]) & (fit < 1)
        sol = linprog(
            np.ones(s.size),
            A_ub=-matrix[active],
            b_ub=-np.ones(active.sum()),
            bounds=(0, None),
            options={"primal_feasibility_tolerance": 1e-10},
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        weights = np.maximum(sol.x, 0)
    worst = np.min(matrix @ weights)
    if not np.isfinite(worst) or worst <= 0:
        raise ArithmeticError("Cannot certify positive coverage")
    weights *= (1 + 4 * s.size * np.finfo(float).eps) / min(worst, 1.0)
    if not np.isfinite(weights).all() or np.min(matrix @ weights) < 1.0:
        raise ArithmeticError("Unresolved coverage deficit")
    return weights
