"""Bracket a signed absorption maximum under a velocity order and depth budget."""

import numpy as np

from methods.absorption_budget.allocation import allocation
from methods.ordered_profiles.order import ordered_profile
from methods.ordered_projection.projection import ordered_projection


def ordered_absorption(weights, radius, budget, *, sweeps=50):
    """Return lower and upper values for each budget on one odd uniform grid.

    Bound the sum of the nonnegative optical depths by budget. Radius is
    the half-width of the allowed line centers in grid cells.
    """
    # Project the detector weights with an inactive peak constraint.
    peak = np.max(np.abs(weights), initial=1.)
    r, _ = ordered_projection(weights, radius, peak, sweeps)
    w = np.asarray(weights, float)
    value, price = allocation(r, 1., budget, opacity=True)
    b = np.asarray(budget, float)

    # The optimal absorbed fraction for r increases with r, preserving order.
    use = r > 0
    fraction = np.maximum(r[use] - price[..., None], 0.) / r[use]
    lower = fraction @ w[use]

    # Before the second gain level enters, avoid subtracting nearly equal
    # prices. Split even a tiny budget equally over the tied maxima.
    top = r == r.max()
    first = price >= r[~top].max(initial=0.)
    height = -np.expm1(-b / top.sum())
    lower = np.maximum(0., np.where(first, height * w[top].sum(), lower))

    # Even before convergence, every feasible fraction is ordered and
    # bounded by the absorption from spending the whole budget in one cell.
    residual, _ = ordered_profile(w - r, radius)
    cap = -np.expm1(-b)
    return lower, np.maximum(lower, value + cap * residual)
