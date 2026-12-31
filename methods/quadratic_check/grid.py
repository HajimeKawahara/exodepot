"""Cross-check a scalar minimum for a sum of unary and pair polynomials."""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def _max_at_unit(a, b):
    # max a*x + b*x*x on [-1, 1]
    return -a*a/(4*b) if 2*b < -abs(a) else abs(a)+b


def lower_minimum(unary, pairs, intervals=8):
    """Bound min on [-1,1]^d given coefficients in the basis [x, x**2].

    unary[i] has two coefficients. pairs[i, j] is a 2-by-2 array for
    the term [x_i,x_i**2] @ C @ [x_j,x_j**2].T, with i < j.
    Add the constant separately. The returned bound uses floating point.
    """
    a = np.asarray(unary)
    if a.ndim != 2 or not a.size or a.shape[1] != 2 or np.iscomplexobj(a):
        raise ValueError("Need two real coefficients per coordinate.")
    a = a.astype(float)
    if (not np.isfinite(a).all() or not isinstance(intervals, (int, np.integer))
            or intervals < 1):
        raise ValueError("Need finite values and a positive interval count.")
    m, d, e = intervals + 1, len(a), len(pairs)
    u = np.linspace(-1., 1., m)
    grid = np.column_stack((u, u*u))
    node = a @ grid.T
    edges = np.empty((e, m, m))
    curvature = a[:, 1].copy()
    for h, ((i, j), raw) in enumerate(pairs.items()):
        c = np.asarray(raw)
        if (not all(isinstance(x, (int, np.integer)) for x in (i, j))
                or not 0 <= i < j < d or c.shape != (2, 2) or np.iscomplexobj(c)):
            raise ValueError("Use increasing index pairs and real 2-by-2 matrices.")
        c = c.astype(float)
        if not np.isfinite(c).all():
            raise ValueError("Need finite coefficients.")
        edges[h] = grid @ c @ grid.T
        curvature[i] += _max_at_unit(*c[1])
        curvature[j] += _max_at_unit(*c[:, 1])
    correction = np.maximum(0., curvature).sum() / intervals**2

    # Add a function of each endpoint to its edge and subtract it from
    # that node. Optimize the sum of the individual minima. The first
    # value of each added function can be fixed at zero without loss.
    n = d + e
    mat = sparse.lil_matrix((d*m + e*m*m, n + 2*e*m))
    for i in range(d):
        mat[i*m:(i+1)*m, i] = 1.
    for h, pair in enumerate(pairs):
        rows = d*m + h*m*m + np.arange(m*m).reshape(m, m)
        mat[rows.ravel(), d+h] = 1.
        for b, i in enumerate(pair):
            for k in range(1, m):
                col = n + (2*h+b)*m + k
                mat[i*m+k, col] = 1.
                mat[(rows.T if b else rows)[k], col] = -1.
    result = linprog(np.r_[-np.ones(n), np.zeros(2*e*m)], mat.tocsr(),
                     np.r_[node.ravel(), edges.ravel()], bounds=(None, None),
                     method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    # Re-evaluate from arbitrary prices, without relying on feasibility.
    msg = result.x[n:].reshape(e, 2, m)
    for (i, j), edge, (left, right) in zip(pairs, edges, msg):
        node[i] -= left
        node[j] -= right
        edge += left[:, None] + right[None, :]
    discrete = node.min(axis=1).sum() + edges.min(axis=(1, 2)).sum()
    lower = discrete - correction
    if not np.isfinite(lower):
        raise FloatingPointError("Rescale the input.")
    return dict(lower=lower, grid=discrete, gap_allowance=correction,
                solver=-result.fun)
