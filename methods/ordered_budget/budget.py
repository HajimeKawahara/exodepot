"""Support of a velocity order with both height and total-strength limits."""

import numpy as np

from methods.ordered_profiles.order import ordered_profile


def budget_profile(weights, radius, budget):
    """Return an upper value, a maximizing profile and the sum-constraint price.

    The final axis is an odd uniform grid. The radius is in grid cells.
    Profiles lie between zero and one. Their sums cannot exceed budget.
    Leading dimensions index independent rows with the same scalar budget.
    """
    if np.ndim(budget) or np.iscomplexobj(budget) or not np.isfinite(budget) or budget < 0:
        raise ValueError("Expected a nonnegative finite scalar budget")
    value, unconstrained = ordered_profile(weights, radius)
    y = np.asarray(weights, dtype=float)
    n = y.shape[-1]
    a = y.reshape(-1, n)
    x = unconstrained.reshape(-1, n).astype(float)
    upper = np.array(value, copy=True).reshape(-1)
    price = np.zeros_like(upper)
    ix = np.flatnonzero(x.sum(1) > budget)
    if len(ix):
        # Intersect the two affine objectives from a large and a small
        # support set. Their mixture attains the budget at this price.
        big = x[ix].copy()
        small = np.zeros_like(big)
        for _ in range(n + 1):
            w = a[ix]
            large, short = big.sum(1), small.sum(1)
            p = np.maximum(0, (w * (big - small)).sum(1) / (large - short))
            height, mid = ordered_profile(w - p[:, None], radius)
            fraction = (budget - short) / (large - short)
            mix = fraction[:, None] * big + (1 - fraction[:, None]) * small
            bound = height + p * budget
            x[ix], upper[ix], price[ix] = mix, bound, p
            gap = bound - (w * mix).sum(1)
            count = mid.sum(1)
            active = gap > 64 * np.finfo(float).eps * np.abs(w).sum(1)
            if not np.any(active):
                break
            if np.any(active & ((count >= large) | (count <= short))):
                raise ArithmeticError("Rescale weights and check nearly tied maxima")
            left = count > budget
            big[left] = mid[left]
            small[~left] = mid[~left]
            big, small, ix = big[active], small[active], ix[active]
        else:
            raise ArithmeticError("Budget price did not converge")
    return upper.reshape(y.shape[:-1]), x.reshape(y.shape), price.reshape(y.shape[:-1])
