"""Exact lower bound on the worst absolute value of anchored quadratic sections."""

from fractions import Fraction
from itertools import product
from operator import index


def power_floor(rows, weights):
    """Bound max_j |f_j(x)| from below on [-1,1]^d.

    Map tuples of coordinates to tuples of sampled outputs. Include the
    origin, every axis endpoint and four corners per included pair. All
    numbers must be convertible to fractions. A float means its stored
    binary value. Weights may be signed and need not be normalized.
    """
    w = tuple(map(Fraction, weights))
    norm = sum(map(abs, w))
    if not rows or not norm:
        raise ValueError("Supply rows and a nonzero weight vector")
    d = len(next(iter(rows)))
    y, edges = {}, set()
    for x, values in rows.items():
        x = tuple(map(index, x))
        active = tuple(i for i, t in enumerate(x) if t)
        if (not d or len(x) != d or len(values) != len(w)
                or len(active) > 2 or any(abs(t) > 1 for t in x)):
            raise ValueError("Expected compatible axis and pair samples")
        if len(active) == 2:
            edges.add(active)
        y[x] = sum(a * Fraction(b) for a, b in zip(w, values)) / norm
    if len(y) != 1 + 2*d + 4*len(edges):
        raise ValueError("Incomplete stencil")

    # Expand just the weighted polynomial. At the knots ±1 the
    # noncentral cardinal polynomials are (x² ± x)/2.
    zero = y[(0,)*d]
    sides = (-1, 1)
    axis = {(i, s): y[(0,)*i + (s,) + (0,)*(d-i-1)] - zero
            for i in range(d) for s in sides}
    cost = sum(abs(sum(s**a * axis[i, s] for s in sides)) / 2
               for i in range(d) for a in (0, 1))
    for i, j in edges:
        residual = {}
        for s, t in product(sides, repeat=2):
            x = [0]*d
            x[i], x[j] = s, t
            residual[s, t] = y[tuple(x)] - zero - axis[i, s] - axis[j, t]
        for a, b in product((0, 1), repeat=2):
            cost += abs(sum(s**a * t**b * v for (s, t), v in residual.items())) / 4
    return max(Fraction(), abs(zero) - cost)
