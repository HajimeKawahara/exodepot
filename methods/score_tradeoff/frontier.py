"""Bound a second concave score at a specified floor on the first."""

from typing import NamedTuple

import numpy as np


class Tradeoff(NamedTuple):
    lower: float
    upper: float
    mixture: np.ndarray | None
    limiting_row: int | None


def tradeoff(scores, weights, ceilings, floor):
    """Combine attainable score pairs and upper bounds on weighted sums.

    Require a common convex feasible set and two concave scores.
    A missing mixture means the supplied points do not reach the floor.
    A negative infinite upper bound certifies infeasibility.
    """
    def real(x):
        if np.iscomplexobj(x):
            raise ValueError("Expected real inputs")
        x = np.asarray(x, float)
        if not np.isfinite(x).all():
            raise ValueError("Expected finite inputs")
        return x

    g, w, u, f = map(real, (scores, weights, ceilings, floor))
    for a in (g, w):
        if a.ndim != 2 or a.shape[1] != 2 or not len(a):
            raise ValueError("Expected nonempty pairs")
    if u.shape != (len(w),) or f.ndim or np.any(w < 0) or np.any(~w.any(axis=1)):
        raise ValueError("Expected nonzero nonnegative weights, one ceiling per row and one floor")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        attained = np.max(w @ g.T, axis=1)
        if np.any((u < attained) & ~np.isclose(u, attained, rtol=1e-12, atol=1e-12)):
            raise ValueError("Ceiling contradicted by an attainable score")
        u = np.maximum(u, attained)
        a, b = w.T
        only = b == 0
        reject = np.flatnonzero(only & (u < a * f))
        if len(reject):
            return Tradeoff(-np.inf, -np.inf, None, int(reject[0]))
        limits = np.divide(u - a * f, b, out=np.full_like(u, np.inf), where=~only)
        row = int(limits.argmin()) if not only.all() else None
        upper = float(limits.min())

        # Vertices of the simplex cut by a single half-space.
        x, y = g.T
        ok = np.flatnonzero(x >= f)
        if not len(ok):
            return Tradeoff(-np.inf, upper, None, row)
        k = ok[y[ok].argmax()]
        best = y[k]
        mix = np.zeros(len(x))
        mix[k] = 1.
        for i in np.flatnonzero(x < f):
            t = (x[ok] - f) / (x[ok] - x[i])
            values = t * y[i] + (1 - t) * y[ok]
            j = values.argmax()
            if values[j] > best:
                best = values[j]
                mix.fill(0.)
                mix[i], mix[ok[j]] = t[j], 1 - t[j]
        return Tradeoff(float(best), max(upper, float(best)), mix, row)
