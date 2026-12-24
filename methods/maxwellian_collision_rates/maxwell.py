"""Maxwellian rate coefficients on a finite incident energy interval."""

import numpy as np


def rate_coefficient(energy_ev, cross_section_cm2, temperature_k, mass_kg):
    """Average sigma*v with a supplied reduced mass. Return cm^3/s per temperature."""
    e = np.asarray(energy_ev, float)
    sigma = np.asarray(cross_section_cm2, float)
    temp = np.asarray(temperature_k, float)
    if (
        e.ndim != 1
        or e.size < 2
        or e.shape != sigma.shape
        or e[0] < 0
        or not np.all(np.isfinite(e))
        or np.any(np.diff(e) <= 0)
    ):
        raise ValueError(
            "Supply matching vectors on an increasing nonnegative energy grid"
        )
    if np.any(sigma < 0) or not np.all(np.isfinite(sigma)):
        raise ValueError("Cross sections must be finite and nonnegative")
    if (
        not np.all(np.isfinite(temp) & (temp > 0))
        or np.ndim(mass_kg)
        or not np.isfinite(mass_kg)
        or mass_kg <= 0
    ):
        raise ValueError("Temperature and scalar mass must be finite and positive")

    kt = 1.380649e-23 * temp
    theta = kt[..., None] / 1.602176634e-19
    d = np.diff(e) / theta
    # Integrate both linear basis functions of E*sigma against exp(-E/kT).
    beta = -np.expm1(-d) / d
    left = np.where(
        d < 1e-3, d * (0.5 + d * (-1 / 6 + d * (1 / 24 - d / 120))), 1 - beta
    )
    right = np.where(
        d < 1e-3, d * (0.5 + d * (-1 / 3 + d * (1 / 8 - d / 30))), beta - np.exp(-d)
    )
    y = e * sigma
    integral = np.sum(
        np.exp(-e[:-1] / theta) * (left * y[:-1] + right * y[1:]) / theta, axis=-1
    )
    return 100 * np.sqrt(8 * kt / (np.pi * mass_kg)) * integral
