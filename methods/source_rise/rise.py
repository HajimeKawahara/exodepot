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
