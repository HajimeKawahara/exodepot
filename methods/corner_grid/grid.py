"""Differentiable spline interpolation with a missing high-x, low-y corner."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import softmax

from exojax.opacity.diffgrid.core import cubic_hermite_interpolation as hermite


def _pair(corner):
    p = np.asarray(corner, dtype=float)
    if p.shape != (2,) or not np.isfinite(p).all():
        raise ValueError("Need two finite corner coordinates")
    return p


def _weights(knots):
    eye = np.eye(len(knots))
    slopes = jnp.asarray(CubicSpline(knots, eye)(knots, 1))
    x, v = jnp.asarray(knots), jnp.asarray(eye)

    def evaluate(t):
        i = jnp.clip(jnp.searchsorted(x, t) - 1, 0, len(x) - 2)
        w = hermite(t, x[i], x[i + 1], v[i], v[i + 1], slopes[i], slopes[i + 1])
        return jnp.where((x[0] <= t) & (t <= x[-1]), w, jnp.nan)

    return evaluate


def surface(x, y, values, corner=None):
    """Build a JAX callable on (x, y) for a table with optional trailing channels.

    Use NaN exactly where x > corner[0] and y < corner[1]. Both coordinates
    of the corner must be interior knots. Outside the domain return NaN.
    """
    a, b, v = (np.asarray(z, dtype=float) for z in (x, y, values))
    if any(
        u.ndim != 1 or len(u) < 2 or not np.isfinite(u).all() or np.any(np.diff(u) <= 0)
        for u in (a, b)
    ):
        raise ValueError("Need increasing finite knot vectors")
    if v.shape[:2] != (a.size, b.size) or not v.size:
        raise ValueError("Leading axes must index the knots")
    shape = v.shape[2:]
    full, entire = _weights(a), _weights(b)
    if corner is None:
        data = v.reshape(a.size * b.size, -1)

        def weights(x, y):
            return jnp.outer(full(x), entire(y)).ravel()
    else:
        f, w = _pair(corner)
        if f not in a[1:-1] or w not in b[1:-1]:
            raise ValueError("The corner must be at interior knots")
        i, j = np.count_nonzero(a <= f), np.count_nonzero(b < w)
        if not np.isnan(v[i:, :j]).all():
            raise ValueError("Mark the excluded corner with NaN")
        short, upper = _weights(a[:i]), _weights(b[j:])
        data = np.concatenate(
            [v[:i, :j].reshape(i * j, -1), v[:, j:].reshape(a.size * (b.size - j), -1)]
        )

        def weights(x, y):
            # Both pieces use the same full-length row at y = w.
            t = jax.lax.cond(y < w, entire, lambda u: jnp.pad(upper(u), (j, 0)), y)
            first = jnp.outer(short(jnp.where(x > f, f, x)), t[:j])
            rest = jnp.outer(full(x), t[j:])
            z = jnp.concatenate([first.ravel(), rest.ravel()])
            return jnp.where((x <= f) | (y >= w), z, jnp.nan)

    if not np.isfinite(data).all():
        raise ValueError("Missing values in the retained table")
    table = jnp.asarray(data)

    def evaluate(p):
        return (weights(*p[:2]) @ table).reshape(shape)

    return evaluate


def boxes(lower, upper, corner=None):
    """Starts, widths and prior masses of the disjoint uniform boxes.

    The user bounds must already lie within the outer knot rectangle.
    Additional coordinates share the same bounds in both pieces.
    """
    lo, hi = (np.asarray(a, dtype=float) for a in (lower, upper))
    if lo.ndim != 1 or lo.size < 2 or lo.shape != hi.shape or not np.all(lo < hi):
        raise ValueError("Need matching vectors of increasing bounds")
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("Nonfinite bounds")
    lo, hi = lo[None], hi[None]
    if corner is not None:
        c = _pair(corner)
        lo, hi = lo.repeat(2, axis=0), hi.repeat(2, axis=0)
        hi[0, :2] = np.minimum(hi[0, :2], c)
        lo[1, 1] = max(lo[1, 1], c[1])
        keep = (hi > lo).all(axis=1)
        if not keep.any():
            raise ValueError("Prior has no supported volume")
        lo, hi = lo[keep], hi[keep]
    widths = hi - lo
    return lo, widths, softmax(np.log(widths[:, :2]).sum(axis=1))
