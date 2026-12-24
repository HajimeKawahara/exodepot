"""Trade cumulative local losses against emission from gas outside a velocity interval."""
import numpy as np
from methods.ordered_budget.budget import budget_profile


def exchange_bound(gain, loss, radius, budget=None, *, side=0, extra_gain=None):
    """Bound a signed response to a change q + a - l of a line.

    Profiles use unit peak, an optional sum limit and an odd uniform grid.
    q is ordered with radius in grid cells. a is nonnegative with support
    outside the allowed centers. l is a nonnegative loss. side=0 bounds
    both tails, +1 only the right, -1 only the left. Leading axes are
    independent rows. Return the ordered support and nonnegative arrays
    pricing a and l. See the derivation in the README.
    """
    if isinstance(side, bool) or side not in (-1, 0, 1):
        raise ValueError("Need side -1, 0 or 1")
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("Need a nonnegative integer radius")
    values = (gain, loss, gain if extra_gain is None else extra_gain)
    if any(np.iscomplexobj(v) for v in values):
        raise ValueError("Need real response weights")
    w, u, v = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in values))
    if not w.ndim or not w.size or w.shape[-1] % 2 == 0:
        raise ValueError("Need a nonempty odd grid on the last axis")
    if not all(np.isfinite(x).all() for x in (w, u, v)):
        raise ValueError("Need finite response weights")
    n = w.shape[-1] // 2
    m = min(n, int(radius))
    j = np.arange(-n, n + 1)
    x = w
    tail = abs(j) > m
    if side:
        # In oriented coordinates pad on the left to center [-left, m].
        # No sample to the right can force a point in the padding.
        left = n + (n + m) % 2
        x = np.pad(w[..., ::side], [(0, 0)] * (w.ndim - 1) + [(left - m, 0)])
        tail = side * j > m
        m = (left + m) // 2
    total = x.shape[-1] if budget is None else budget
    value, _, price = budget_profile(x, m, total)
    p = price[..., None]
    return value, np.where(tail, np.maximum(v - p, 0.), 0.), np.maximum(u + p, 0.)
