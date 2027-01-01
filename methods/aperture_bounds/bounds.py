"""Rational bounds on a normalized spectral projection, starting at stored pixels."""

from fractions import Fraction
from math import isqrt
from operator import index
from typing import NamedTuple

import numpy as np


class Block(NamedTuple):
    count: int
    cross: int
    power: int
    template_l1: int
    residual_l1: int
    bits: int


def block(template, observed, model, bits=38):
    """Summarize same-shape binary64 arrays in grid units with integer products."""
    bits = index(bits)
    if not 0 <= bits <= 1023:
        raise ValueError("Invalid number of fractional bits")
    shape = np.shape(template)

    def quantize(x):
        a = np.asarray(x)
        if a.shape != shape or not a.size or a.dtype != np.float64:
            raise ValueError("Use nonempty, equally shaped binary64 arrays")
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = np.ldexp(a, bits)
        if not np.all(np.abs(scaled) < 2**51):
            raise ValueError("Nonfinite input or too many fractional bits")
        return np.rint(scaled).astype(np.int64).ravel().astype(object)

    u = quantize(template)
    r = quantize(observed) - quantize(model)
    return Block(u.size, u @ r, u @ u, sum(abs(u)), sum(abs(r)), bits)


def absolute_bounds(blocks, digits=9):
    """Enclose |sum w u (y-m)| / sqrt(sum w u^2) for (block, weight) pairs.

    Include one adjacent binary64 step in either direction at each input.
    Weights are fixed positive ratios. The input blocks must be genuine.
    """
    digits = index(digits)
    if not 0 <= digits <= 1000:
        raise ValueError("Invalid number of decimal places")
    a = da = p = dp = Fraction(0)
    for b, weight in blocks:
        n, c, v, u, r, bits = map(index, b)
        w = Fraction(weight)
        if w <= 0 or min(v, u, r) < 0 or n <= 0 or not 0 <= bits <= 1023:
            raise ValueError("Invalid block or weight")
        scale = w / (1 << (2 * bits))
        a += scale * c
        da += scale * (2 * u + r + 2 * n)
        p += scale * v
        dp += scale * (2 * u + n)
    if p <= dp:
        raise ValueError("Template power not separated from zero")
    scale = 10**digits
    lo = (scale * max(0, abs(a) - da)) ** 2 / (p + dp)
    hi = (scale * (abs(a) + da)) ** 2 / (p - dp)
    # Integer square roots of rounded-down quotients, with one guard unit above.
    return Fraction(isqrt(int(lo)), scale), Fraction(isqrt(int(hi)) + 1, scale)
