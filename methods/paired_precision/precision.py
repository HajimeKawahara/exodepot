"""Per-measurement precision for a two-sided test on paired observations."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


def noise_limit(half_sum, bracket, *, threshold=3.0, power=0.8):
    """Invert mean Gaussian detection probability for equally weighted signals.

    Return the common standard deviation of each independent measurement
    or None if the crossing lies outside the given positive noise bracket.
    """
    a = np.asarray(half_sum, dtype=float)
    low, high = bracket
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected a nonempty vector of finite half-sums")
    if not np.isfinite([low, high, threshold, power]).all() or not 0 < low < high:
        raise ValueError("use finite settings and an increasing positive bracket")
    if threshold <= 0 or not 2 * ndtr(-threshold) < power < 1:
        raise ValueError("use a positive threshold and power above the null rate and below one")

    def residual(sd):
        z = np.sqrt(2.0) * a / sd
        return np.mean(ndtr(z - threshold) + ndtr(-z - threshold)) - power

    if residual(low) < 0 or residual(high) > 0:
        return None
    return brentq(residual, low, high, xtol=np.nextafter(0.0, 1.0))
