"""Signed contrasts of measured depths with uncertain multiplicative corrections."""
from typing import NamedTuple

import numpy as np
from methods.stellar_mixture.mixture import support


class Bound(NamedTuple):
    upper: float
    offset_response: float
    sd: float


class Corrected:
    """For one visit, correct (depth - offset) by a flux ratio n / d."""

    def __init__(self, depth, covariance, numerator, denominator):
        y, c, n, d = [np.array(a, dtype=float, copy=True)
                      for a in (depth, covariance, numerator, denominator)]
        if (y.ndim != 1 or not y.size or c.shape != (y.size, y.size)
                or any(a.ndim != 2 or len(a) != len(y) or not a.size for a in (n,d))
                or not all(np.isfinite(a).all() for a in (y,c,n,d))
                or n.min() < 0 or d.min() <= 0):
            raise ValueError("Check data, covariance and positive flux dimensions.")
        if not np.allclose(c, c.T, atol=0, rtol=1e-12):
            raise ValueError("Expected a symmetric covariance.")
        c = (c+c.T)/2
        np.linalg.cholesky(c)
        self.depth, self.num, self.den = y, n, d
        self.cov, self.abs_cov = c, abs(c)
        low = n.min(1)/d.max(1)
        high = n.max(1)/d.min(1)
        self.center = (low+high)/2
        self.radius = (high-low)/2

    def bound(self, weights):
        h = np.asarray(weights, float)
        if h.shape != self.depth.shape or not np.isfinite(h).all():
            raise ValueError("Need one finite weight per channel.")
        def maximum(v):
            return support(v, self.den, self.num).upper
        a = h*self.center
        b = abs(h)*self.radius
        # Each corrected weight is in [a-b, a+b]. Bound the linear and
        # quadratic variations of its variance around the center.
        z = self.cov @ a
        variance = a @ z + 2*b @ abs(z) + b @ (self.abs_cov @ b)
        if not np.isfinite(variance) or variance < 0:
            raise FloatingPointError("Check covariance units and conditioning.")
        return Bound(maximum(h*self.depth), max(maximum(h), maximum(-h)),
                     float(np.sqrt(variance)))
