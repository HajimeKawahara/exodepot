"""Linear separation of two spectral families given signed support bounds."""
from typing import NamedTuple
import numpy as np

from methods.spectral_separation.separation import separate


class Gap(NamedTuple):
    weights: np.ndarray | None
    lower: float
    upper: float
    steps: int


def _ask(fn, w):
    x, bound = fn(w.copy())
    x = np.asarray(x, float)
    if x.shape != w.shape or not np.isfinite(x).all() or not np.isfinite(float(bound)):
        raise ValueError("expected a finite witness vector and support bound")
    attained = w @ x
    if attained > bound + 1e-10 * max(1., abs(attained)):
        raise ValueError("witness exceeds support bound")
    return x, max(float(bound), attained)


def search(a, b, support_a, support_b, *, steps=40, tol=1.e-5):
    """Use whitened seed columns and callbacks returning (feasible point, upper).

    Each callback must bound the maximum dot product in a supplied direction
    over its entire family, including the seed points. A scores higher than B.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (a.ndim != 2 or b.ndim != 2 or not a.size or not b.size or len(a) != len(b)
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not isinstance(steps, int) or steps < 1 or not 0 < tol < np.inf):
        raise ValueError("expected two channel by seed matrices, positive tolerance and steps")
    center = b[:, :1].copy()
    lower, upper, best = 0., np.inf, None
    for i in range(1, steps + 1):
        # Distances between the current points are preserved by this QR.
        q, r = np.linalg.qr(np.column_stack((a, b)) - center, mode="reduced")
        fit = separate(*np.split(r, [a.shape[1]], axis=1), np.eye(len(r)), tol=tol/10)
        upper = min(upper, fit.upper)
        if fit.weights is None or upper - lower <= tol:
            break
        w = q @ fit.weights
        w /= np.linalg.norm(w)
        x, hi = _ask(support_a, -w)
        y, hj = _ask(support_b, w)
        if (-w @ a).max() > hi + 1e-9 or (w @ b).max() > hj + 1e-9:
            raise ValueError("a known column exceeds the support bound")
        gap = -hi - hj
        if gap > lower:
            lower, best = gap, w
        if upper - lower <= tol:
            break
        if np.any(np.all(a == x[:, None], axis=0)) and np.any(np.all(b == y[:, None], axis=0)):
            break
        a, b = np.column_stack((a, x)), np.column_stack((b, y))
    if lower > upper + 1e-9 * max(1., upper):
        raise ValueError("inconsistent support bounds or precision loss")
    return Gap(best, lower, max(upper, lower), i)
