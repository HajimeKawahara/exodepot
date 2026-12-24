"""One-cell H-minus bound-free kinetics in a prescribed thermal bath."""

from typing import NamedTuple

import numpy as np

H = 6.62607015e-27  # erg s
K = 1.380649e-16  # erg/K
C = 2.99792458e10  # cm/s


class Balance(NamedTuple):
    departure: float
    density_cm3: float
    detachment_s: float
    spontaneous_s: float
    stimulated_s: float
    extinction_cm1: np.ndarray
    emissivity_hz: np.ndarray
    radiative_heating: float


def hminus_balance(
    frequency_hz,
    weight_hz,
    sigma_cm2,
    occupation,
    temperature_k,
    lte_density_cm3,
    collision_loss_s=0.0,
):
    """Return steady H- abundance, signed opacity and net energy absorbed by gas.

    Supply the bare photodetachment cross section, without stimulated terms.
    The three loss and formation coefficients are per particle, with formation
    normalized to the LTE density. Inverse collisions use the same thermal bath.
    """
    nu, width, sigma, n = [
        np.asarray(x, float) for x in (frequency_hz, weight_hz, sigma_cm2, occupation)
    ]
    if (
        nu.ndim != 1
        or not nu.size
        or any(a.shape != nu.shape for a in (width, sigma, n))
    ):
        raise ValueError("Expected four matching spectral vectors")
    if any(np.any(~np.isfinite(a) | (a < 0)) for a in (nu, width, sigma, n)) or np.any(
        nu == 0
    ):
        raise ValueError("Use positive frequencies and finite nonnegative inputs")
    bath = np.asarray([temperature_k, lte_density_cm3, collision_loss_s], float)
    if (
        bath.shape != (3,)
        or not np.all(np.isfinite(bath))
        or np.any(bath[:2] <= 0)
        or bath[2] < 0
    ):
        raise ValueError(
            "Expected positive temperature and LTE density and nonnegative loss"
        )

    b = np.exp(-H * nu / (K * temperature_k))
    weight = 8 * np.pi * (nu / C) ** 2 * sigma * width
    photo = weight @ n
    spontaneous = weight @ b
    stimulated = weight @ (b * n)
    if photo + collision_loss_s == 0:
        raise ValueError("No destruction channel to determine the steady density")
    departure = (spontaneous + stimulated + collision_loss_s) / (
        photo + collision_loss_s
    )
    extinction = sigma * lte_density_cm3 * (departure - b)
    emissivity = sigma * lte_density_cm3 * b * (2 * H * nu**3 / C**2)
    work = lte_density_cm3 * (weight @ (H * nu * ((departure - b) * n - b)))
    return Balance(
        departure,
        lte_density_cm3 * departure,
        photo,
        spontaneous,
        stimulated,
        extinction,
        emissivity,
        work,
    )
