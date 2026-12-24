"""Positive fits with a residual radius, resource prices and column generation."""

from typing import NamedTuple

import clarabel
import numpy as np
from scipy.sparse import csc_matrix, eye, vstack


class Fit(NamedTuple):
    weights: np.ndarray
    slack: float
    objective: float
    lower: float
    direction: np.ndarray
    prices: np.ndarray


def conic_mixture(matrix, data, loads, limits, *, cost=None, radius=0.,
                   relaxation=None, penalty=1., batch=12, steps=64, tolerance=1e-7):
    """Minimize cost @ w + penalty * t over w >= 0, t >= 0.

    Require norm(data - matrix @ w) <= radius + t and
    loads @ w <= limits + relaxation * t. Row zero must give a
    hard positive budget on all columns. Return a feasible solution
    and a numerical lower bound. Always inspect the gap.
    """
    def real(x):
        if np.iscomplexobj(x) or not np.all(np.isfinite(x)):
            raise ValueError("Expected finite real inputs")
        return np.asarray(x, float)

    X, y, A, b = map(real, (matrix, data, loads, limits))
    if X.ndim != 2 or A.ndim != 2 or not X.size or not A.size:
        raise ValueError("Expected nonempty matrices")
    n, m = X.shape
    k = len(A)
    c = np.zeros(m) if cost is None else real(cost)
    v = np.zeros(k) if relaxation is None else real(relaxation)
    if (A.shape, y.shape, b.shape, c.shape, v.shape) != ((k, m), (n,), (k,), (m,), (k,)):
        raise ValueError("Incompatible shapes")
    if np.any(A[0] <= 0) or v[0] or np.any(v < 0) or np.any(b[v == 0] <= 0):
        raise ValueError("Invalid budget or relaxation")
    real([radius, penalty, tolerance])
    if radius < 0 or penalty <= 0 or tolerance < 0 or steps < 1 or batch < 1:
        raise ValueError("Invalid solver controls")

    opt = clarabel.DefaultSettings()
    opt.verbose = False
    opt.max_threads = 1
    opt.tol_gap_abs = opt.tol_gap_rel = opt.tol_feas = 1e-10
    upper, lower = np.inf, -np.inf
    used = np.zeros(m, bool)
    price = (X.T @ y * (penalty / max(np.linalg.norm(y), 1e-30)) - c) / A[0]
    for _ in range(steps):
        count = min(batch, m - int(used.sum()))
        used[np.argpartition(price, -count)[-count:]] = True
        d = int(used.sum()) + 1
        residual = np.zeros((n + 1, d))
        residual[0, -1] = -1.
        residual[1:, :-1] = X[:, used]
        G = vstack([np.column_stack((A[:, used], -v)), -eye(d), residual], format="csc")
        cones = [clarabel.NonnegativeConeT(k + d), clarabel.SecondOrderConeT(n + 1)]
        solution = clarabel.DefaultSolver(csc_matrix((d, d)), np.r_[c[used], penalty],
                                          G, np.r_[b, np.zeros(d), radius, y], cones, opt).solve()
        if solution.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
            raise ArithmeticError(str(solution.status))

        w = np.zeros(m)
        w[used] = np.maximum(0., solution.x[:-1])
        w /= max(1., ((A @ w)[v == 0] / b[v == 0]).max())
        t = max(np.linalg.norm(y - X @ w) - radius,
                ((A @ w - b)[v > 0] / v[v > 0]).max(initial=0.))
        value = c @ w + penalty * t
        if value < upper:
            upper, primal = value, (w, t)

        # Repair the dual against every column, including all omitted ones.
        z = np.asarray(solution.z)
        p, u = np.maximum(0., z[:k]), -z[-n:]
        scale = max(1., (np.linalg.norm(u) + p @ v) / penalty)
        u, p = u / scale, p / scale
        price = (X.T @ u - A.T @ p - c) / A[0]
        p[0] += max(0., price.max())
        bound = y @ u - radius * np.linalg.norm(u) - b @ p
        if bound > lower:
            lower, dual = bound, (u, p)
        if upper - lower <= tolerance or used.all() or price.max() <= 0:
            break
        price[used] = -np.inf
    return Fit(*primal, upper, lower, *dual)
