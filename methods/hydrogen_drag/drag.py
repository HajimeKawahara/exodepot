"""Friction between neutral atomic hydrogen and protons at a common temperature."""
import numpy as np

K = 1.380649e-16
MU = 1.6735575e-24 / 2


def _check(*xs):
    arrays = np.broadcast_arrays(*(np.asarray(x, float) for x in xs))
    for x in arrays:
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError("Expected finite nonnegative values")
    return arrays


def _rate(t, u):
    # Pinto & Galli (2008), Eq. 37 and Table 2, relative speed in km/s.
    v = np.hypot(u, np.sqrt(8 * K * t / (np.pi * MU)) * 1e-5)
    if np.any(t <= 0) or np.any(v < 1):
        raise ValueError("Need T > 0 K and rms speed >= 1 km/s")
    return 2.13e-9 * v**.75


def drag_heat(temperature, neutral, proton, speed):
    """Heating in erg cm^-3 s^-1 given K, two densities in cm^-3 and drift in km/s."""
    t, h, p, u = _check(temperature, neutral, proton, speed)
    return MU * h * p * _rate(t, u) * (u * 1e5)**2


def speed_limit(temperature, neutral, proton, cooling):
    """Largest drift speed in km/s with friction no larger than a local cooling rate."""
    t, h, p, q = _check(temperature, neutral, proton, cooling)
    if np.any(h == 0) or np.any(p == 0):
        raise ValueError("A finite limit requires both populations")
    # Keeping either the thermal or the drift term alone underestimates heating.
    a = MU * h * p * 1e10
    hi = np.minimum(np.sqrt(q / (a * _rate(t, 0.))), (q / (a * 2.13e-9))**(1 / 2.75))
    lo = np.zeros_like(hi)
    for _ in range(48):
        v = .5 * (lo + hi)
        allowed = a * v**2 * _rate(t, v) <= q
        lo, hi = np.where(allowed, v, lo), np.where(allowed, hi, v)
    return hi
