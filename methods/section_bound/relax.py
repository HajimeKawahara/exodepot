"""Minimax lower bounds for centered three-knot sections on a box."""

import itertools

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def lower_bound(nodes, values, radius=1., pieces=1):
    """Bound min_x max_j f_j(x) on a centered sub-box of [-1, 1]^d.

    Supply the origin, all +/- axis points and all four corners for each
    included pair, in any row order. Each column of values is interpolated
    by anchored quadratics with the specified pair terms. To bound the
    maximum absolute mismatch include both signs as separate columns.
    The returned coordinate is a feasible point, not necessarily optimal.
    """
    x, y = np.asarray(nodes), np.asarray(values)
    if (x.ndim != 2 or y.ndim != 2 or not x.shape[1] or not y.shape[1]
            or len(x) != len(y) or np.iscomplexobj(x) or np.iscomplexobj(y)
            or not np.all(np.isin(x, [-1, 0, 1])) or not np.isfinite(y).all()
            or np.any(np.count_nonzero(x, axis=1) > 2)):
        raise ValueError("Use real three-knot axial and pair samples.")
    d = x.shape[1]
    if not isinstance(pieces, (int, np.integer)) or pieces < 1 or np.iscomplexobj(radius):
        raise ValueError("Use a positive piece count and real radii.")
    r = np.broadcast_to(np.asarray(radius, float), (d,))
    if not np.all((r >= 0) & (r <= 1)):
        raise ValueError("Radii must lie between zero and one.")
    lookup = dict(zip(map(tuple, x), y.astype(float)))
    pairs = sorted({tuple(np.flatnonzero(row)) for row in x if np.count_nonzero(row) == 2})
    if len(lookup) != len(x) or len(x) != 1 + 2*d + 4*len(pairs):
        raise ValueError("Incomplete or repeated sections.")

    # Reduce each section to its anchored increment. Convert Lagrange
    # weights at the end, middle and end of each piece to Bernstein form.
    eye = np.eye(d, dtype=int)
    zero = lookup[(0,)*d]
    u = np.linspace(-1, 1, 2*pieces + 1)
    knots = u[2*np.arange(pieces)[:, None] + np.arange(3)].ravel()
    v = r[:, None] * knots
    mat = np.stack([v*(v-1)/2, 1-v*v, v*(v+1)/2], axis=-1)
    mat[:, 1::3] = 2*mat[:, 1::3] - (mat[:, ::3]+mat[:, 2::3])/2
    axis = np.array([[lookup[tuple(t*a)] - zero for t in (-1, 0, 1)] for a in eye])
    k = len(knots)
    blocks = list(mat @ axis)
    for i, j in pairs:
        pair = np.array([lookup[tuple(a*eye[i]+b*eye[j])] - zero
                         - axis[i, a+1] - axis[j, b+1]
                         for a, b in itertools.product((-1, 0, 1), repeat=2)])
        mesh = np.kron(mat[i], mat[j])
        blocks.append(mesh @ pair)
    obj = np.vstack(blocks)
    if not np.isfinite(obj).all():
        raise FloatingPointError("Rescale the problem.")

    # Nonnegative node and edge distributions. Each node sums to one.
    # Each edge has the two endpoint distributions as marginals.
    offsets = np.cumsum([0] + list(map(len, blocks)))
    n = len(obj)
    m = d + 2*k*len(pairs)
    eq = sparse.lil_matrix((m, n))
    rhs = np.zeros(m)
    for i in range(d):
        eq[i, i*k:(i+1)*k] = 1.
        rhs[i] = 1.
    for h, pair in enumerate(pairs):
        ids = offsets[d+h] + np.arange(k*k).reshape(k, k)
        for b, i in enumerate(pair):
            for t in range(k):
                row = d + (2*h+b)*k + t
                eq[row, i*k+t] = -1.
                eq[row, (ids.T if b else ids)[t]] = 1.
    eq = eq.tocsr()
    upper = np.column_stack((obj.T, -np.ones(len(zero))))
    ans = linprog(np.r_[np.zeros(n), 1.], upper, -zero,
                  sparse.hstack((eq, sparse.csr_matrix((m, 1)))), rhs,
                  bounds=[(0., None)]*n + [(None, None)], method="highs")
    if not ans.success:
        raise ArithmeticError(ans.message)

    # Any convex combination of the output columns minorizes their max.
    # Subtract equality terms and minimize each unit-mass block separately.
    p = np.maximum(-ans.ineqlin.marginals, 0.)
    p /= p.sum()
    a = ans.eqlin.marginals
    slack = obj @ p - eq.T @ a
    lower = zero @ p + rhs @ a + np.minimum.reduceat(slack, offsets[:-1]).sum()
    if not np.isfinite(lower):
        raise ArithmeticError("Nonfinite multiplier check.")
    point = np.sum(ans.x[:d*k].reshape(d, k) * v, axis=1)
    return dict(lower=lower, weights=p, relaxation=ans.fun, point=point.clip(-r, r))
