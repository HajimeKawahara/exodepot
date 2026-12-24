"""An absorption limit for shifts with a quadratic cost on a uniform grid."""
import numpy as np


def _nonnegative(*arrays):
    for x in arrays:
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError("Expected finite nonnegative data")


def shift_efficiency(depth, spacing, cost):
    """Squared differences of sqrt(depth) per unit displacement squared and cost."""
    tau = np.asarray(depth, float)
    c = np.broadcast_to(np.asarray(cost, float), tau.shape[:-1])
    dx = float(spacing)
    _nonnegative(tau, c, dx)
    if not tau.ndim or not tau.shape[-1] or dx == 0 or np.any(c == 0):
        raise ValueError("Need samples, positive spacing and positive cost")
    slope = np.diff(np.sqrt(tau), prepend=0., append=0., axis=-1) / dx
    return np.sum(slope**2, axis=-1) / c


def absorption_bound(rest, weights, efficiency, budget):
    """Upper bound on the signed sum of absorbed fractions after shifting layers.

    The last axis holds uniform velocity samples. Supply one efficiency per
    ray, using the largest shift_efficiency of the layers on that ray.
    Include quadrature in weights and in the layer costs. A scalar budget or
    an array of budgets gives an output of the same shape.
    """
    tau, w = np.broadcast_arrays(np.asarray(rest, float), np.asarray(weights, float))
    eta = np.broadcast_to(np.asarray(efficiency, float), tau.shape[:-1])
    energy = np.asarray(budget, float)
    _nonnegative(tau, eta, energy)
    if not tau.ndim or not tau.shape[-1] or not np.isfinite(w).all():
        raise ValueError("Need a spectral axis and finite weights")
    absorption = -np.expm1(-tau)
    base = np.sum(w * absorption)
    transmission = np.exp(-tau)
    cap = abs(w) * np.where(w > 0, transmission, absorption)
    # In the improving direction the derivative can only decrease on
    # the outward side of the maximum of 2r exp(-r^2), r = sqrt(tau).
    slope = np.where((w > 0) == (tau >= .5),
                     2 * np.sqrt(tau) * transmission, np.sqrt(2 / np.e))
    a2 = eta[..., None] * (w * slope)**2
    use = (a2 > 0) & (cap > 0)
    if not np.any(use):
        return base + np.zeros_like(energy)
    # Maximize sum min(a*z, cap) on a nonnegative Euclidean ball.
    # Free entries have z = t*a. Saturate in order of increasing cap/a^2.
    s, h = a2[use], cap[use]
    order = np.argsort(-s / h)
    s, h = s[order], h[order]
    needed = (h / np.sqrt(s))**2
    paid = np.r_[0., np.cumsum(needed)]
    gain = np.r_[0., np.cumsum(h)]
    free = np.r_[np.cumsum(s[::-1])[::-1], 0.]
    breaks = paid[:-1] + needed * (free[:-1] / s)
    i = np.searchsorted(breaks, energy, side="right")
    return base + gain[i] + np.sqrt(np.maximum(0., energy - paid[i]) * free[i])
