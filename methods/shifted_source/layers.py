"""Best layer source and terminal depth at every integer spectral shift."""

import jax
import jax.numpy as jnp
from exojax.signal.convolve import convolve_same


def shifted(weights, profile, depths, maximum, rise, background=0., *, attenuation=None):
    """Return contrast, terminal knot index, source per cell and grey background.

    With n weights and n+2m opacity samples, output shifts are -m through m.
    The profile at shift k is profile[m-k:m-k+n]. Supply an odd n, a
    strictly increasing depth mesh from zero, and scalar limits. Emission
    weights act on emitted radiance. The optional attenuation weights act
    on the positive amount lost and default to minus the emission weights.
    Use float64. Use vmap over profiles or detector directions.
    """
    a = (weights, profile, depths, maximum, rise, background)
    if any(jnp.iscomplexobj(x) for x in a) or (attenuation is not None and jnp.iscomplexobj(attenuation)):
        raise ValueError("Expected real inputs.")
    w, f, t, s, d, b = (jnp.asarray(x, float) for x in a)
    n = w.size
    if w.ndim != 1 or n % 2 != 1 or f.ndim != 1 or f.size < n or f.size % 2 != 1:
        raise ValueError("Expected odd vector lengths and a profile covering the weights.")
    if t.ndim != 1 or t.size < 2 or s.ndim or d.ndim or b.ndim:
        raise ValueError("Expected at least two depths and scalar limits.")
    m = (f.size - n)//2
    valid = (jnp.all(jnp.isfinite(w)) & jnp.all(jnp.isfinite(f) & (f >= 0.))
             & jnp.all(jnp.isfinite(t)) & (t[0] == 0.) & jnp.all(jnp.diff(t) > 0.)
             & jnp.isfinite(s) & jnp.isfinite(b) & (b >= 0.) & (d >= 0.) & (d <= s))
    p = -jnp.expm1(-t[:, None] * f)

    def scores(u):
        q = jax.vmap(convolve_same, in_axes=(0, None))(p, u[::-1])
        return q[:, n//2:n//2 + 2*m + 1][:, ::-1].T

    q = scores(w)
    loss = -q
    if attenuation is not None:
        u = jnp.asarray(attenuation, float)
        if u.shape != w.shape:
            raise ValueError("Attenuation weights must match emission weights.")
        valid = valid & jnp.all(jnp.isfinite(u))
        loss = scores(u)

    step = jax.lax.cummax(q, 1)
    delta = jnp.diff(q, axis=1)
    free = jnp.cumsum(jnp.maximum(delta, 0.), axis=1)
    free = jnp.pad(free, ((0, 0), (1, 0)))
    value = (s-d)*step + d*free + b*jnp.maximum(loss, 0.)
    end = value.argmax(axis=1)
    i = jnp.arange(t.size)
    front = jnp.where(i <= end[:, None], q, -jnp.inf).argmax(axis=1)
    source = (s-d)*(i[:-1] < front[:, None]) + d*(delta > 0.)
    source = jnp.where(i[:-1] < end[:, None], source, 0.)
    bg = b*(loss[jnp.arange(end.size), end] > 0.)
    return (jnp.where(valid, value.max(axis=1), jnp.nan),
            jnp.where(valid, end, -1), jnp.where(valid, source, jnp.nan),
            jnp.where(valid, bg, jnp.nan))
