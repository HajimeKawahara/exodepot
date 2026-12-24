"""Cooling time and length on a prescribed steady trajectory."""

import numpy as np


def cooling_steps(energy, loss, speed):
    """Integrate dt = -dE / loss and dx = speed dt along the last axis.

    Specific energy is nonincreasing. Speed and net loss per unit mass
    vary linearly with E in each interval. Use consistent units.
    A nonpositive loss blocks traversal of a nonzero energy drop.
    """
    e, q, v = np.broadcast_arrays(*(np.asarray(x, float) for x in (energy, loss, speed)))
    if not e.ndim or e.shape[-1] < 2:
        raise ValueError("Supply at least two nodes.")
    if not all(np.isfinite(x).all() for x in (e, q, v)) or np.any(v <= 0):
        raise ValueError("Use finite inputs and positive speeds.")
    drop = -np.diff(e, axis=-1)
    if np.any(drop < 0):
        raise ValueError("Energy must be nonincreasing.")

    a, b = q[..., :-1], q[..., 1:]
    ok = np.minimum(a, b) > 0
    high = np.where(ok, np.maximum(a, b), 1.)
    low = np.where(ok, np.minimum(a, b), 1.)
    v_high = np.where(a > b, v[..., :-1], v[..., 1:])
    v_low = np.where(a > b, v[..., 1:], v[..., :-1])

    # With x from 0 at high loss to 1 at low loss, the weights of the
    # endpoint speeds integrate (1-x) and x against dx / (1-u*x).
    u = (high - low) / high
    close = u < 1.e-3
    d = np.where(close, 1., u)
    moderate = u < .5
    small_log = -np.log1p(-np.where(moderate, u, 0.))
    log_ratio = np.where(moderate, small_log, np.log(high) - np.log(low))
    total = log_ratio / d
    upper = (1. - (low / high) * total) / d
    total = np.where(close, 1. + u * (.5 + u * (1/3 + u/4)), total)
    upper = np.where(close, .5 + u * (1/6 + u * (1/12 + u/20)), upper)
    scale = np.where(ok | (drop == 0), drop / high, np.inf)
    return scale * total, scale * (upper * v_high + (total - upper) * v_low)
