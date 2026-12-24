"""Interpolate supplied even Stark profiles that already include thermal broadening."""

import numpy as np


def stark_profile(
    velocity,
    temperature,
    density,
    thermal_sigma,
    temperatures,
    densities,
    offsets,
    profiles,
    extra_sigma=0.0,
):
    """Return a density per velocity on a uniform symmetric odd grid.

    Positive table values have axes (temperature, electron density, |v|/sigma).
    Input and target offsets use the corresponding thermal standard deviation.
    No atomic tables, wing extrapolation or density floor are assumed.
    """
    v, ts, ns, x, table = [
        np.asarray(a, float)
        for a in (velocity, temperatures, densities, offsets, profiles)
    ]
    for grid in (v, ts, ns, x):
        if (
            grid.ndim != 1
            or grid.size < 2
            or not np.all(np.isfinite(grid))
            or np.any(np.diff(grid) <= 0)
        ):
            raise ValueError("Use strictly increasing finite grids")
    step = v[1] - v[0]
    if (
        v.size % 2 != 1
        or not np.allclose(v, -v[::-1], atol=step * 1e-9, rtol=0)
        or not np.allclose(np.diff(v), step, atol=0, rtol=1e-9)
    ):
        raise ValueError("Supply an odd uniform velocity grid centered at zero")
    if (
        ts[0] <= 0
        or ns[0] <= 0
        or x[0] != 0
        or table.shape != (ts.size, ns.size, x.size)
        or not np.all(np.isfinite(table) & (table > 0))
    ):
        raise ValueError(
            "Use positive T, density and profiles with offsets starting at zero"
        )
    if not (0 < thermal_sigma < np.inf and 0 <= extra_sigma < np.inf):
        raise ValueError("Expected positive thermal width and nonnegative extra width")
    u = np.abs(v) / thermal_sigma
    if np.max(u) > x[-1]:
        raise ValueError("Requested velocities exceed the tabulated wings")

    def bracket(grid, target):
        if not grid[0] <= target <= grid[-1]:
            raise ValueError("Target outside the table")
        i = max(0, np.searchsorted(grid, target) - 1)
        f = np.log(target / grid[i]) / np.log(grid[i + 1] / grid[i])
        return [(i, 1 - f), (i + 1, f)]

    def unit(y):
        return y / (step * y.sum())

    def gaussian(sigma):
        return unit(np.exp(-0.5 * (v / sigma) ** 2))

    shape = np.zeros_like(v)
    for i, a in bracket(ts, temperature):
        for j, b in bracket(ns, density):
            # log(profile) is exactly linear in squared offset for a Gaussian.
            curve = np.interp(u * u, x * x, np.log(table[i, j]))
            shape += a * b * unit(np.exp(curve - curve.max()))
    if extra_sigma == 0:
        return shape
    # Convolve the departure and restore the thermal core once.
    delta = shape - gaussian(thermal_sigma)
    broadened = step * np.convolve(delta, gaussian(extra_sigma), mode="same")
    result = gaussian(np.hypot(thermal_sigma, extra_sigma)) + broadened
    if result.min() < -1.0e-12 * result.max():
        raise ValueError(
            "Negative broadened profile. Check resolution and wing coverage"
        )
    return unit(np.maximum(result, 0.0))
