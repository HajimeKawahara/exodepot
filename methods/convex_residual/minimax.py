"""Bracket the smallest worst absolute residual in a finite convex hull."""

from fractions import Fraction
from typing import NamedTuple

import numpy as np
from scipy.optimize import linprog


class Bracket(NamedTuple):
    lower: Fraction
    upper: Fraction
    contrast: tuple
    weights: tuple


def _normalize(values, n, nonnegative):
    x = tuple(map(Fraction, values))
    if len(x) != n or (nonnegative and min(x) < 0):
        raise ValueError("Check vector size and mixture signs")
    scale = sum(map(abs, x))
    if not scale:
        raise ValueError("Supply a nonzero vector")
    return tuple(v / scale for v in x)


def check(rows, contrast, weights):
    """Certify bounds on the supplied numbers, even with an inexact optimizer."""
    x = [tuple(map(Fraction, row)) for row in rows]
    if not x or not x[0] or any(len(a) != len(x[0]) for a in x):
        raise ValueError("Expected a nonempty rectangular array")
    c = _normalize(contrast, len(x[0]), False)
    w = _normalize(weights, len(x), True)

    def dot(a, b):
        return sum(i * j for i, j in zip(a, b))

    lower = max(Fraction(0), min(dot(a, c) for a in x))
    upper = max(abs(dot(column, w)) for column in zip(*x))
    return Bracket(lower, upper, c, w)


def solve(rows):
    """Find a mixture and signed contrast by linear programming, then check both."""
    x = np.asarray(rows, dtype=object)
    if x.ndim != 2 or not x.size:
        raise ValueError("Expected rows of residuals")
    data = np.array([[float(Fraction(v)) for v in row] for row in x])
    if not np.isfinite(data).all():
        raise ValueError("Expected finite inputs")
    n, m = data.shape
    data /= np.max(abs(data)) or 1.
    a = np.column_stack([np.vstack([data.T, -data.T]), -np.ones(2 * m)])
    r = linprog(np.r_[np.zeros(n), 1.], a, np.zeros(2 * m),
                [np.r_[np.ones(n), 0.]], [1.], method="highs")
    if not r.success:
        raise ArithmeticError(r.message)
    dual = -r.ineqlin.marginals
    c = dual[:m] - dual[m:]
    if not c.any():
        c[0] = 1.
    return check(x, c, r.x[:-1].clip(0))
