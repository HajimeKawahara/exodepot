"""Isopycnic control for passive neutral particles in an atomic gas."""
from typing import NamedTuple

import numpy as np


class Loading(NamedTuple):
    mass_ratio: np.ndarray
    extra: np.ndarray


def loading(thermal_unit, electrons, abundance, mass):
    """Compare to atomic H. thermal_unit = kT/m_H, mass = m_neutral/m_H.

    The ratios electrons and abundance are per H nucleus. Broadcast over
    cells. The signed change in specific support has units of thermal_unit.
    """
    u, x, y, q = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (thermal_unit, electrons, abundance, mass))
    )
    if not all(np.isfinite(v).all() for v in (u, x, y, q)):
        raise ValueError("finite inputs required")
    if (u <= 0).any() or (q <= 0).any() or (y < 0).any() or (x < 0).any():
        raise ValueError("positive thermal unit and mass, nonnegative number ratios required")
    with np.errstate(over="raise", invalid="raise"):
        ratio = 1 + q * y
        extra = u * (y / ratio) * ((1 + x) * q - 1)
    return Loading(ratio, extra)
