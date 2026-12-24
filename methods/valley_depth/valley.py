"""Bracket the smallest sampled valley of profiles in an affine image of a ball."""
import numpy as np
from scipy.optimize import minimize


def depth(values):
    """Maximum drop below both flanks for an ordered vector, allowing plateaus."""
    y = np.asarray(values)
    if y.ndim != 1 or not y.size or np.iscomplexobj(y) or not np.all(np.isfinite(y)):
        raise ValueError("Expected one finite real profile")
    y = y.astype(float, copy=False)
    left = np.maximum.accumulate(y)
    right = np.maximum.accumulate(y[::-1])[::-1]
    return np.max(np.minimum(left, right)-y)


def _pairs(y, m):
    # Return the worst decrease before m and the worst increase after m.
    for a, start, step in [(y[:m+1], 0, 1), (y[m:][::-1], len(y)-1, -1)]:
        j = int(np.argmax(np.maximum.accumulate(a)-a))
        if j:
            i = int(np.argmax(a[:j+1]))
            yield start+step*i, start+step*j


def bracket(center, response, maxiter=40, *, limits=None, start=None):
    """Bound min depth(center + response @ z) for ||z|| <= 1.

    Return a lower bound, upper bound, feasible z and individual pivot
    lower bounds. The matrix has one row per sample. Optional limits
    (H, h) require H @ z <= h. Supply a strictly feasible start if zero
    is outside the interior of the cut ball. Check the numerical gap.
    """
    y, A = map(np.asarray, (center, response))
    best = depth(y)
    if (A.ndim != 2 or len(A) != len(y) or not A.size or np.iscomplexobj(A)
            or not np.all(np.isfinite(A)) or maxiter < 1):
        raise ValueError("Expected a finite real response and a positive iteration limit")
    y, A = y.astype(float), A.astype(float)
    n = A.shape[1]
    H, h = (np.empty((0, n)), np.empty(0)) if limits is None else map(np.asarray, limits)
    point = np.zeros(n) if start is None else np.asarray(start)
    if (point.shape != (n,) or h.ndim != 1 or H.shape != (len(h), n)
            or any(np.iscomplexobj(a) or not np.all(np.isfinite(a)) for a in (H, h, point))
            or np.linalg.norm(point) >= 1. or np.any(H@point >= h)):
        raise ValueError("Expected real limits and a strictly feasible starting point")
    point = point.astype(float)
    best = depth(y+A@point)
    origin = point
    slack = h-H@origin
    size = np.maximum(1., np.linalg.norm(H, axis=1))
    half = dict(type='ineq', fun=lambda v: (h-H@v[:-1])/size,
                jac=lambda v: np.c_[-H/size[:, None], np.zeros(len(h))])
    bounds = np.zeros(len(y))
    obj = np.r_[np.zeros(n), 1.]
    unit = dict(type='ineq', fun=lambda v: 1.-v[:-1]@v[:-1],
                jac=lambda v: np.r_[-2.*v[:-1], 0.])
    for m in range(len(y)):
        if best == 0.:
            break
        active = set()
        u = point
        for _ in range(maxiter):
            pairs = set(_pairs(y+A@u, m))
            if pairs <= active:
                break
            active.update(pairs)
            i, j = np.asarray(sorted(active)).T
            a, b = y[i]-y[j], A[i]-A[j]
            scale = np.maximum(1., np.linalg.norm(b, axis=1))
            rows = np.c_[-b, np.ones(len(a))]/scale[:, None]
            cone = dict(type='ineq', fun=lambda v: rows@v-a/scale,
                        jac=lambda v: rows)
            init = np.r_[u, max(0., np.max(a+b@u))]
            r = minimize(lambda v: v[-1], init, jac=lambda v: obj, method='SLSQP',
                         bounds=[(None, None)]*n+[(0., None)], constraints=[cone, unit]+([half] if len(h) else []),
                         options=dict(ftol=1.e-12, maxiter=180))
            if not np.isfinite(r.x).all() or not np.isfinite(r.multipliers).all():
                break
            # Every nonnegative subprobability gives a dual lower bound.
            w = np.maximum(r.multipliers[:len(a)], 0.)/scale
            w /= max(1., w.sum())
            t = np.maximum(r.multipliers[len(a)+1:], 0.)/size
            bounds[m] = max(bounds[m], w@a-t@h-np.linalg.norm(w@b+t@H))
            u = r.x[:-1]/max(1., np.linalg.norm(r.x[:-1]))
            # Move toward the interior anchor to repair any constraint violation.
            if np.any(H@u > h):
                f = max((H@(u-origin))/slack)
                u = origin+(u-origin)*(1.-1.e-12)/f
            gap = depth(y+A@u)
            if gap < best:
                best, point = gap, u
            if bounds[m] >= best:
                break
    return bounds.min(), best, point, bounds
