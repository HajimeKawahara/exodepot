"""Exact affine upper certificate for a quadratic score on a simplex."""
from fractions import Fraction
from typing import NamedTuple


class Ceiling(NamedTuple):
    intercept: Fraction
    price: Fraction
    error: Fraction

    def at(self, limit):
        """Upper bound when every mixture residual has absolute value <= limit."""
        limit = Fraction(limit)
        if limit < 0:
            raise ValueError("Use a nonnegative limit")
        return self.intercept + self.price * limit


def bound(g, h, residual, center, contrast, factor, scale):
    """Bound g.x - x.H.x/2 for common mixtures x. See README for the proof.

    The integer rows of factor divided by scale approximate a square root
    of H. The center and signed contrast may be inexact proposals.
    """
    def vector(v):
        return tuple(map(Fraction, v))

    def dot(a, b):
        return sum(i*j for i, j in zip(a, b, strict=True))

    g, w, c = map(vector, (g, center, contrast))
    h, z = ([vector(row) for row in arr] for arr in (h, residual))
    b = [tuple(map(Fraction, row)) for row in factor]
    scale = Fraction(scale)
    n = len(g)
    if (not n or len(w) != n or min(w) < 0 or not sum(w)
            or any(len(a) != n for a in [h, z, b])
            or any(len(a) != n for a in h) or h != list(zip(*h))
            or any(len(a) != len(c) for a in z)
            or any(len(a) != len(b[0]) for a in b)
            or any(x.denominator != 1 for row in b for x in row) or scale <= 0):
        raise ValueError("Check dimensions, symmetry, weights and scaled factor")
    b = [tuple(map(int, row)) for row in b]
    sw = sum(w)
    w = [v/sw for v in w]
    err = max(abs(h[i][j] - dot(u, b[j])/scale**2)
              for i, u in enumerate(b) for j in range(i+1))
    hw = [dot(row, w) for row in h]
    offset = dot(w, hw)/2 + 2*err
    intercept = offset + max(g[i]-hw[i]-dot(z[i], c) for i in range(n))
    return Ceiling(intercept, sum(map(abs, c), Fraction(0)), err)
