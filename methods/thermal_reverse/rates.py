"""Use ideal level potentials for inverse collisional transitions."""

import jax.numpy as jnp
from exogibbs.thermo.levels import lte_level_potentials


def reverse_rate(forward, delta_h):
    """Reverse a thermal rate using delta_h = h_destination - h_source.

    The forward rate is nonnegative. A zero rate stays zero, with a
    one-sided rate derivative only when the multiplier is representable.
    """
    q, delta = jnp.asarray(forward), jnp.asarray(delta_h)
    delta = delta.astype(jnp.result_type(q, delta, float))
    # The full exponential can underflow or overflow before scaling q.
    zero = (q == 0) & (delta > jnp.log(jnp.finfo(delta.dtype).max))
    factor = jnp.exp(jnp.where(zero, -jnp.inf, 0.5 * delta))
    inverse = (q * factor) * factor
    valid = (q >= 0) & jnp.isfinite(delta) & jnp.isfinite(inverse)
    return jnp.where(valid, inverse, jnp.nan)


def collision_matrix(down, temperature_k, energy_k, weights):
    """Complete a [source, destination] matrix using the strict lower triangle.

    Put levels in order of increasing energy. Only downward collisions are
    authoritative. The leading axes of down and temperature must broadcast.
    Supply E/k_B and T in K. Return a zero diagonal and the input rate units.
    """
    h = lte_level_potentials(0.0, temperature_k, energy_k, weights)
    n = h.shape[-1]
    a = jnp.asarray(down)
    if a.shape[-2:] != (n, n) or n < 2:
        raise ValueError("Expected square matrices for at least two levels")
    i, j = jnp.triu_indices(n, 1)
    d = a[..., j, i]
    up = reverse_rate(d, h[..., i] - h[..., j])
    shape = (*up.shape[:-1], n, n)
    rate = jnp.zeros(shape, dtype=up.dtype).at[..., j, i].set(d).at[..., i, j].set(up)
    ok = jnp.all(jnp.isfinite(d) & (d >= 0), axis=-1) & jnp.isfinite(h).all(-1)
    ok &= jnp.isfinite(up).all(-1)
    ok &= jnp.all(jnp.diff(jnp.asarray(energy_k, dtype=h.dtype)) >= 0)
    return jnp.where(ok[..., None, None], rate, jnp.nan)
