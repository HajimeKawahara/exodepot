"""Steady meridional mass circulation in concentric shells."""
from typing import NamedTuple

import numpy as np


class Flow(NamedTuple):
    speed: np.ndarray
    flux: np.ndarray
    coefficient: np.ndarray


def overturn(radius, density, speed, *, close_base=True):
    """Solve continuity for v_theta = speed(r) sin(theta) with a sealed top.

    Supply n+1 positive increasing radii and n piecewise constant mass
    densities and signed speeds. For a closed base remove the unique
    uniform speed offset that seals both faces. Flux is the coefficient
    of cos(theta) in r^2 rho v_r at each interface. Within a cell the
    radial speed is (coefficient / r^2 - speed) cos(theta).
    """
    args = radius, density, speed
    if any(np.iscomplexobj(x) for x in args):
        raise ValueError("Use real inputs.")
    r, rho, u = [np.asarray(x, dtype=float) for x in args]
    if (u.ndim != 1 or not len(u) or rho.shape != u.shape or r.shape != (len(u)+1,)
            or not all(np.isfinite(a).all() for a in (r, rho, u))
            or np.any(r <= 0) or np.any(rho <= 0) or np.any(np.diff(r) <= 0)):
        raise ValueError("Expected increasing positive radii and one density and speed per shell.")
    weight = rho * np.diff(r) * (r[1:] + r[:-1])
    if close_base:
        u = u - u[0]
        u = u - (weight @ u) / weight.sum()
    flux = np.r_[np.cumsum((weight * u)[::-1])[::-1], 0.]
    coefficient = flux[1:] / rho + u * r[1:]**2
    if not all(np.isfinite(a).all() for a in (flux, coefficient)):
        raise ArithmeticError("Rescale the inputs.")
    return Flow(u, flux, coefficient)
