"""Bounds for line radiance from a source with limited inward rise."""

import jax
import jax.numpy as jnp


def envelopes(weights, profile, depths):
    """Return lower and upper brackets for two linear support functions.

    The last weight axis is spectral. The opacity profile is a vector
    on that axis. Depths are strictly increasing from zero. The returned
    last axis gives one bound for each positive depth limit. Use float64.
    """
    w, f, t = (jnp.asarray(x, float) for x in (weights, profile, depths))
    if w.ndim == 0 or f.ndim != 1 or not f.size or f.size != w.shape[-1]:
        raise ValueError("Supply a profile on the last weight axis.")
    if t.ndim != 1 or t.size < 2:
        raise ValueError("Supply at least two depths.")
    h = jnp.diff(t)
    valid = (jnp.all(jnp.isfinite(f) & (f >= 0)) & jnp.all(jnp.isfinite(t))
             & (t[0] == 0.) & jnp.all(h > 0.))
    valid = valid & jnp.all(jnp.isfinite(w), axis=-1, keepdims=True)
    tau = f[:, None] * t
    slope = f[:, None] * jnp.exp(-tau)
    p = w @ (-jnp.expm1(-tau))
    k = w @ slope
    second = (jnp.abs(w) * f) @ slope[:, :-1]
    third = (jnp.abs(w) * f**2) @ slope[:, :-1]

    # A nonincreasing source is a positive mixture of prefixes.
    peak = jnp.maximum(p[..., :-1], p[..., 1:])
    axis = peak.ndim - 1
    step_lo = jax.lax.cummax(peak, axis)
    step_hi = jax.lax.cummax(peak + h**2 * second / 8., axis)

    # Any bounded source can use the positive part of k. Between knots,
    # interpolate k linearly and integrate its curvature error bound.
    free_lo = jnp.cumsum(jnp.maximum(jnp.diff(p), 0.), axis)
    pos = jnp.maximum(k, 0.)
    area = h * (pos[..., :-1] + pos[..., 1:]) * .5
    free_hi = jnp.cumsum(area + h**3 * third / 12., axis)
    return tuple(jnp.where(valid, x, jnp.nan)
                 for x in (step_lo, jnp.minimum(step_hi, free_hi), free_lo, free_hi))


def backlit(weights, attenuation, profile, depths, maximum, rise, background):
    """Bracket a contrast with loss at the same unknown column depth.

    The two weight arrays act on the emitted light and the positive amount
    of absorbed light, respectively. Use opposite weights for a signed sum
    of line excesses. Source maximum, allowed rise and background ceiling
    broadcast against the leading weight dimensions. The final axis of
    each result indexes the positive depth limits.
    """
    w, a = jnp.broadcast_arrays(jnp.asarray(weights, float), jnp.asarray(attenuation, float))
    f, t = jnp.asarray(profile, float), jnp.asarray(depths, float)
    s, d, b = (jnp.asarray(v, float)[..., None] for v in (maximum, rise, background))
    valid = (jnp.isfinite(s) & jnp.isfinite(d) & jnp.isfinite(b)
             & (d >= 0.) & (s >= d) & (b >= 0.)
             & jnp.all(jnp.isfinite(a), axis=-1, keepdims=True))
    lo, hi, u, v = envelopes(w, f, t)
    tau = f[:, None] * t
    q = a @ (-jnp.expm1(-tau))
    err = (jnp.abs(a) * f**2) @ jnp.exp(-tau[:, :-1]) * (jnp.diff(t)**2 / 8.)
    # At a knot the source may switch off before the background enters.
    lower = (s-d)*lo + d*u + b*jnp.maximum(q[..., 1:], 0.)
    # For any depth inside a cell the best emission at the right knot
    # remains an upper bound, even if the background peaks earlier.
    loss = jnp.maximum(q[..., :-1], q[..., 1:]) + err
    upper = (s-d)*hi + d*v + b*jnp.maximum(loss, 0.)
    return tuple(jnp.where(valid, jax.lax.cummax(x, x.ndim - 1), jnp.nan)
                 for x in (lower, upper))
