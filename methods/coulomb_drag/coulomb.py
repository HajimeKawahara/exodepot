"""Chandrasekhar friction and the lower drift branch for Maxwellian fluids."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc


def _positive(x):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected finite nonnegative magnitudes")
    return x


def drag(speed):
    """Dimensionless Coulomb drag G(x) at nonnegative relative speed x."""
    x = _positive(speed)
    with np.errstate(over="ignore"):
        t = x * x
    # The regularized lower incomplete gamma avoids cancellation in erf.
    small = t < 1e-6
    h = np.where(small, t, 0.0)
    series = (2 / (3 * np.sqrt(np.pi))) * x * (1 - h * (3/5 - h * (3/14)))
    return np.where(small, series, 0.5 * gammainc(1.5, t) / np.where(small, 1, t))


PEAK_SPEED = brentq(lambda x: x * np.exp(-x*x) / np.sqrt(np.pi) - drag(x), 0.5, 1.5)
MAX_DRAG = float(drag(PEAK_SPEED))


def drift(load):
    """Lower root of G(x) = load. Return NaN above the maximum friction."""
    y = _positive(load)
    a = np.minimum(y, MAX_DRAG)
    # G(x)/x decreases from the slope at zero to MAX_DRAG/PEAK_SPEED.
    lo = (1.5 * np.sqrt(np.pi)) * a
    hi = (PEAK_SPEED / MAX_DRAG) * a
    for _ in range(53):
        mid = lo + 0.5 * (hi - lo)
        below = drag(mid) < a
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    x = np.where(y == MAX_DRAG, PEAK_SPEED, hi)
    return np.where(y > MAX_DRAG, np.nan, x)
