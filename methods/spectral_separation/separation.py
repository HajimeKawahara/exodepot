"""Linear separation of finite spectral families in a noise metric."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import minimize


@dataclass(frozen=True)
class Separation:
    status: str
    weights: np.ndarray | None
    gap: float
    upper: float
    mixture_a: np.ndarray
    mixture_b: np.ndarray
    worst_sd: float | None


def _root(c, n):
    c = np.asarray(c, float)
    if (
        c.shape != (n, n)
        or not np.isfinite(c).all()
        or not np.allclose(c, c.T, rtol=1e-12, atol=0)
    ):
        raise ValueError("expected finite symmetric channel covariance")
    return np.linalg.cholesky(c)


def _closest(a, b):
    """Find a feasible pair on the current faces of the two simplices."""
    m, n = a.shape[1], b.shape[1]
    if m == n == 1:
        return np.ones(1), np.ones(1)
    x = np.column_stack((a, -b))
    x /= np.max(np.abs(x))
    gram = x.T @ x
    rows = np.array([np.arange(m + n) < m, np.arange(m + n) >= m], float)
    start = np.r_[np.ones(m) / m, np.ones(n) / n]
    result = minimize(
        lambda p: p @ gram @ p,
        start,
        jac=lambda p: 2 * gram @ p,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * (m + n),
        constraints=dict(type="eq", fun=lambda p: rows @ p - 1.0, jac=lambda p: rows),
        options=dict(ftol=1e-14, maxiter=500),
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"simplex fit failed: {result.message}")
    # Restore exact nonnegativity and unit sums before using the upper bound.
    left, right = np.split(np.maximum(result.x, 0), [m])
    if min(left.sum(), right.sum()) <= 0:
        raise RuntimeError("empty simplex fit")
    return left / left.sum(), right / right.sum()


def separate(a, b, covariance, *, nuisance=None, alternatives=(), tol=1e-7, steps=80):
    """Separate columns of a from columns of b, with a scoring higher."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (
        a.ndim != 2
        or b.ndim != 2
        or len(a) != len(b)
        or not a.size
        or not b.size
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("expected finite channel by template matrices")
    if not 0 < tol < np.inf or not isinstance(steps, int) or steps < 1:
        raise ValueError("use a positive tolerance and iteration limit")
    root = _root(covariance, len(a))
    others = [_root(c, len(a)) for c in alternatives]

    def white(x):
        return solve_triangular(root, x, lower=True)

    if nuisance is None:
        basis = np.eye(len(a))
    else:
        design = np.asarray(nuisance, float)
        if design.ndim != 2 or len(design) != len(a):
            raise ValueError("expected one nuisance component per column")
        basis = null_space(white(design).T, rcond=1e-12)

    # Center both families on the same template to suppress common baselines.
    center = b[:, :1]
    left, right = (basis.T @ white(x - center) for x in (a, b))
    ia, ib = [0], [0]
    gap, upper, best = 0.0, np.inf, None
    for _ in range(steps):
        pa, pb = _closest(left[:, ia], right[:, ib])
        delta = left[:, ia] @ pa - right[:, ib] @ pb
        distance = np.linalg.norm(delta)
        if distance < upper:
            upper = distance
            ma, mb = np.zeros(a.shape[1]), np.zeros(b.shape[1])
            ma[ia], mb[ib] = pa, pb
        if upper <= tol:
            return Separation("overlap", None, 0.0, upper, ma, mb, None)

        w = solve_triangular(root.T, basis @ (delta / distance), lower=False)
        w /= np.linalg.norm(root.T @ w)
        # The worst endpoints over the full input determine the achieved gap.
        i, j = np.argmin(w @ (a - center)), np.argmax(w @ (b - center))
        value = w @ (a[:, i] - b[:, j])
        if value > gap:
            best, gap = w, value
        if upper - gap <= tol or (i in ia and j in ib):
            break
        if i not in ia:
            ia.append(i)
        if j not in ib:
            ib.append(j)

    if best is None:
        return Separation("unresolved", None, 0.0, upper, ma, mb, None)
    worst = max(np.linalg.norm(r.T @ best) for r in [root, *others])
    return Separation("separated", best, gap, upper, ma, mb, worst)
