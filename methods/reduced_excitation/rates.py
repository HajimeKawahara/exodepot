"""Interpolate a positive Maxwellian electron excitation coefficient in temperature."""

import numpy as np


def excitation(temperature_k, grid_k, upward, gap_k):
    """Return q(T) in the input units for one transition, preserving query shape.

    gap_k is the upper minus lower energy divided by k_B. Hold the
    statistical weights fixed. Only interpolate inside the positive table.
    """
    t, grid, q, gap = [np.asarray(x, float) for x in (temperature_k, grid_k, upward, gap_k)]
    if (
        grid.ndim != 1 or grid.size < 2 or grid.shape != q.shape
        or not np.all(np.isfinite(grid) & (grid > 0))
        or not np.all(np.diff(grid) > 0)
        or not np.all(np.isfinite(q) & (q > 0))
    ):
        raise ValueError("Use positive rates on a strictly increasing positive grid.")
    if gap.ndim or not np.isfinite(gap) or gap < 0:
        raise ValueError("Use one finite nonnegative excitation energy in K.")
    if not np.all((grid[0] <= t) & (t <= grid[-1])):
        raise ValueError("Query temperature outside the tabulated interval.")

    log_grid = np.log(grid)
    if not np.all(np.diff(log_grid) > 0):
        raise ValueError("Temperature knots coincide at log precision.")
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        # Linear interpolation in log T cancels the log(sqrt(T)) term.
        # Subtract before multiplying by gap to retain even high-gap knots.
        log_t = np.log(t)
        log_q = np.interp(log_t, log_grid, np.log(q))
        if gap > 0:
            log_q += gap * (np.interp(log_t, log_grid, 1 / grid) - 1 / t)
        result = np.exp(log_q)
    if not np.all(np.isfinite(result) & (result > 0)):
        raise FloatingPointError("Interpolated coefficient is outside the float range.")
    return result
