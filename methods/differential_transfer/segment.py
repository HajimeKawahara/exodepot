"""Propagate a small physical change through a homogeneous transfer segment."""
import math
from numba import njit


@njit(cache=True)
def _averages(t):
    if t < .125:
        a = g = 0.5
        for i in range(3, 16):
            a = -t * a / i
            g += a
        return 1 - t * g, g
    b = -math.expm1(-t) / t
    return b, (1 - b) / t


@njit(cache=True)
def segment(incident, delta_incident, tau, delta_tau, emission, delta_emission):
    """Return reference exit and mean and their changes. Use integrated inputs.

    Optical depths must be finite and nonnegative in both models. The
    emission input is the emissivity times path length, in intensity units.
    """
    t = tau + delta_tau
    if not (math.isfinite(tau) and math.isfinite(t) and min(tau, t) >= 0):
        raise ValueError("Both optical depths must be nonnegative and finite")
    e = math.exp(-tau)
    ep = math.exp(-t)
    if delta_tau >= 0:
        de = e * math.expm1(-delta_tau)
    else:
        de = -ep * math.expm1(delta_tau)
    b, g = _averages(tau)
    bp, gp = _averages(t)
    if max(tau, t) <= 0.5:
        # Differences of power series. Never subtract nearly equal means.
        x, dx = 0.5, 0.0
        g, dg = x, dx
        for i in range(3, 20):
            dx = -(t * dx + delta_tau * x) / i
            x = -tau * x / i
            g += x
            dg += dx
        db = -t * dg - delta_tau * g
    elif t >= tau:
        db = (-de - delta_tau * b) / t
        dg = (-db - delta_tau * g) / t
    else:
        # Use the larger denominator even when the perturbed depth vanishes.
        db = (-de - delta_tau * bp) / tau
        dg = (-db - delta_tau * gp) / tau
    return (
        e * incident + b * emission,
        b * incident + g * emission,
        ep * delta_incident + de * incident + bp * delta_emission + db * emission,
        bp * delta_incident + db * incident + gp * delta_emission + dg * emission,
    )
