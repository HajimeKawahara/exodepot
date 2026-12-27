"""Sensitivity of finite posterior averages to log weight errors."""
import numpy as np


def probability_bounds(values, log_weights, log_error):
    """Return minimum and maximum normalized probabilities on a fixed grid.

    Each finite log weight can move independently by at most log_error
    (scalar or one bound per component). A weight of -inf stays absent.
    """
    p = np.asarray(values, dtype=float)
    w = np.asarray(log_weights, dtype=float)
    if p.ndim != 1 or not p.size or w.shape != p.shape:
        raise ValueError("expected two nonempty vectors of equal length")
    e = np.broadcast_to(np.asarray(log_error, dtype=float), p.shape)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.all(np.isfinite(e) & (e >= 0)):
        raise ValueError("log error bounds must be finite and nonnegative")
    if not np.isfinite(w.max()):
        raise ValueError("log weights must have a finite maximum")

    keep = np.flatnonzero(np.isfinite(w))
    order = keep[np.argsort(p[keep])]
    p, e = p[order], e[order]
    with np.errstate(over="ignore"):
        w = w[order] - w.max()
        low, high = w - e, w + e
    if not np.all(np.isfinite(low)):
        raise ValueError("relative log weights exceed floating point range")

    def extremum(left, right):
        # Compare moments about p[k]. Equal values cancel even when
        # their mass would make the computed mean round to p[k].
        i, j = 0, len(p)
        while i < j:
            k = (i + j) // 2
            a, b = p < p[k], p > p[k]
            below = np.logaddexp.reduce(left[a] + np.log(p[k] - p[a]))
            above = np.logaddexp.reduce(right[b] + np.log(p[b] - p[k]))
            if below < above:
                i = k + 1
            else:
                j = k
        z = np.concatenate((left[:i], right[i:]))
        with np.errstate(over="ignore", under="ignore"):
            mass = np.exp(z - z.max())
        return float(np.clip((mass * p).sum() / mass.sum(), p[0], p[-1]))

    return extremum(high, low), extremum(low, high)
