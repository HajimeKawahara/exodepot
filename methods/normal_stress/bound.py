"""Lower bound on the missing normal stress at a two-sided interface."""

import numpy as np


def stress_floor(pressure, density, gamma=5.0 / 3.0):
    """Return minimum absolute stress for Mach <= 1, and exclusion at any speed.

    The leading array axis contains the two sides. Each trailing index
    is an independent interface element. Both sides share gamma.
    """
    p, rho = (np.asarray(x, dtype=float) for x in (pressure, density))
    if p.shape != rho.shape or p.ndim < 1 or len(p) != 2:
        raise ValueError("pressure and density must have matching shape (2, ...)")
    if any(not np.all(np.isfinite(x) & (x > 0)) for x in (p, rho)):
        raise ValueError("pressures and densities must be finite and positive")
    if np.ndim(gamma) or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be a finite positive scalar")

    # Normal stress is affine in squared common mass flux. Evaluate both ends.
    with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
        start = p[0] - p[1]
        slope = 1.0 / rho[0] - 1.0 / rho[1]
        stop = start + slope * (gamma * np.min(p * rho, axis=0))
    same_sign = np.sign(start) * np.sign(stop) > 0
    floor = np.where(same_sign, np.minimum(abs(start), abs(stop)), 0.0)
    excluded = (start != 0) & (np.sign(start) * np.sign(rho[1] - rho[0]) >= 0)
    return floor, excluded
