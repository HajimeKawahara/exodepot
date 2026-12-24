"""Bracket a signed absorption maximum under a velocity order and depth budget."""

import numpy as np

from methods.absorption_budget.allocation import allocation
from methods.ordered_profiles.order import ordered_profile
from methods.ordered_projection.projection import _normalized_weights, ordered_projection


def ordered_absorption(weights, radius, budget, *, cost=1.0, sweeps=50):
    """Return lower and upper values for each budget on one odd uniform grid.

    Bound the sum of cost times nonnegative optical depth by budget.
    Cost is positive, scalar or per sample. Radius is the half-width of
    the allowed line centers in grid cells.
    """
    # Project gain per unit cost in the metric of the same costs.
    w = np.asarray(weights)
    c, scale = _normalized_weights(cost, w.shape)
    b = np.asarray(budget) / scale
    ratio = w / c
    peak = np.max(np.abs(ratio), initial=1.)
    r, _ = ordered_projection(ratio, radius, peak, sweeps, weights=c)
    value, price = allocation(c * r, c, b, opacity=True)

    # The optimal absorbed fraction for r increases with r, preserving order.
    use = r > 0
    fraction = np.maximum(r[use] - price[..., None], 0.) / r[use]
    lower = fraction @ w[use]

    # Before the second gain level enters, avoid subtracting nearly equal
    # prices. Assign the same depth to every tied maximum.
    top = r == r.max()
    first = price >= r[~top].max(initial=0.)
    height = -np.expm1(-b / c[top].sum())
    lower = np.maximum(0., np.where(first, height * w[top].sum(dtype=float), lower))

    # Even before convergence, every feasible fraction is ordered and
    # bounded by the absorption from spending the whole budget in one cell.
    residual, _ = ordered_profile(w - c * r, radius)
    cap = -np.expm1(-b / c.min())
    return lower, np.maximum(lower, value + cap * residual)
