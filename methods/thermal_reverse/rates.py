"""Use ideal level potentials for inverse collisional transitions."""

import jax.numpy as jnp
from exogibbs.thermo.levels import lte_level_potentials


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
    up = d * jnp.exp(h[..., i] - h[..., j])
    shape = (*up.shape[:-1], n, n)
    rate = jnp.zeros(shape, dtype=up.dtype).at[..., j, i].set(d).at[..., i, j].set(up)
    ok = jnp.all(jnp.isfinite(d) & (d >= 0), axis=-1) & jnp.isfinite(h).all(-1)
    ok &= jnp.all(jnp.diff(jnp.asarray(energy_k, dtype=h.dtype)) >= 0)
    return jnp.where(ok[..., None, None], rate, jnp.nan)
