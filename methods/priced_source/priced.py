"""Support of a backlit line with costs on opacity and integrated source."""

import jax.numpy as jnp

from methods.source_rise.rise import backlit


def priced(weights, attenuation, profile, depths, maximum, rise, background,
           depth_price, source_price, *, relative=1.e-7):
    """Bracket the supremum with a free terminal depth up to depths[-1].

    Subtract depth_price times terminal depth and source_price times
    the integral of the line source over depth. The last axis of each
    weight vector is spectral. Other arguments except profile, depths
    and relative broadcast on the leading axes. Use float64.
    """
    f, t, r = (jnp.asarray(z, float) for z in (profile, depths, relative))
    if t.ndim != 1 or t.size < 2 or f.ndim != 1 or not f.size or r.ndim:
        raise ValueError("Expected a profile, a depth mesh and scalar relative thickness.")
    w, a = (jnp.asarray(z, float) for z in (weights, attenuation))
    if not w.ndim or not a.ndim or w.shape[-1] != f.size or a.shape[-1] != f.size:
        raise ValueError("Expected weights on the spectrum.")
    m, d, b, h, p, _ = jnp.broadcast_arrays(
        *(jnp.asarray(z, float) for z in (maximum, rise, background, depth_price, source_price)),
        w[..., 0] + a[..., 0])
    valid = (jnp.isfinite(h) & (h >= 0.) & jnp.isfinite(p) & (p >= 0.)
             & (r > 0.) & (r <= 1.) & jnp.all(jnp.isfinite(f) & (f >= 0.)))
    epsilon = r/t[-1]
    # A weak extra opacity sample prices the source integral from below.
    shapes = m.shape + f.shape
    emit = jnp.concatenate((jnp.broadcast_to(w, shapes), (-p/epsilon)[..., None]), axis=-1)
    loss = jnp.concatenate((jnp.broadcast_to(a, shapes), jnp.zeros_like(p[..., None])), axis=-1)
    lo, hi = backlit(emit, loss, jnp.append(f, epsilon), t, m, d, b)
    # Correct a feasible lower bound using 1-exp(-z) <= z. In a cell,
    # charge the smallest possible depth to get an upper bound.
    correction = (.5*m*p*epsilon)[..., None]*t[1:]**2
    lower = jnp.max(lo-correction-h[..., None]*t[1:], axis=-1)
    upper = jnp.max(hi-h[..., None]*t[:-1], axis=-1)
    return tuple(jnp.where(valid, jnp.maximum(z, 0.), jnp.nan) for z in (lower, upper))
