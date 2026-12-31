"""Adiabatic temperature gradient and consistency check for a supplied equation of state."""
from typing import NamedTuple

import numpy as np


class Gradient(NamedTuple):
    adiabatic: np.ndarray
    from_volume: np.ndarray
    cp: np.ndarray


def gradient(temperature, pressure, state, step=1e-4):
    """Evaluate d ln(T) / d ln(P) at constant entropy and conserved composition.

    state(T, P) must return specific enthalpy h and positive specific volume v
    on arrays of the broadcast shape. Use absolute T and P and units with h
    and P*v on the same mass basis. Re-equilibrate the chemical fractions for
    each call when computing an equilibrium derivative. Set step in log units.
    """
    t, p = np.broadcast_arrays(np.asarray(temperature, float), np.asarray(pressure, float))
    if not np.isfinite(step) or not 0 < step < 1:
        raise ValueError("choose a finite log step between zero and one")
    if not t.size or any(np.any(~np.isfinite(x) | (x <= 0)) for x in (t, p)):
        raise ValueError("positive finite temperatures and pressures required")

    def evaluate(x, y):
        h, v = (np.asarray(a, float) for a in state(x, y))
        if h.shape != t.shape or v.shape != t.shape:
            raise ValueError("expected an enthalpy and a volume at each state")
        if not np.all(np.isfinite(h) & np.isfinite(v) & (v > 0)):
            raise ValueError("require finite enthalpy and positive finite volume")
        return h, v

    f = np.exp(step)
    _, v = evaluate(t, p)
    hot, expanded = evaluate(t * f, p)
    cold, contracted = evaluate(t / f, p)
    high, _ = evaluate(t, p * f)
    low, _ = evaluate(t, p / f)
    cp_t = (hot - cold) / (2 * step)
    if np.any(cp_t <= 0) or not np.all(np.isfinite(cp_t)):
        raise ValueError("heat capacity is nonpositive or unresolved")
    from_heat = (p * v - (high - low) / (2 * step)) / cp_t
    from_volume = p * ((expanded - contracted) / (2 * step)) / cp_t
    return Gradient(from_heat, from_volume, cp_t / t)
