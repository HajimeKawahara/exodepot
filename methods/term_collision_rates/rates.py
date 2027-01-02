"""Statistical splitting of LS excitation coefficients with J-level thermal balance."""

import jax.numpy as jnp
from exogibbs.thermo.levels import lte_level_potentials


def split_excitation(excitation, term, temperature_k, energy_k, weights):
    """Return thermal rates [..., source, destination] in the input units.

    Supply a strictly upper triangular term excitation matrix, sorted level
    energies in K and consecutive zero-based term indices in level order.
    Each source sublevel gets the full rate distributed over the upper term
    in proportion to destination degeneracy. Internal rates are zero.
    """
    q = jnp.asarray(excitation)
    ids = jnp.asarray(term)
    e = jnp.asarray(energy_k)
    g = jnp.asarray(weights)
    if q.ndim < 2 or q.shape[-2] != q.shape[-1] or q.shape[-1] < 2:
        raise ValueError("Expected square excitation matrices for at least two terms")
    if (
        ids.shape != e.shape
        or ids.ndim != 1
        or not jnp.issubdtype(ids.dtype, jnp.integer)
    ):
        raise ValueError("Expected an integer term index for each level")
    h = lte_level_potentials(0.0, temperature_k, e, g)
    n = q.shape[-1]
    in_range = jnp.all((ids >= 0) & (ids < n))
    ids = jnp.clip(ids.astype(int), 0, n - 1)
    total = jnp.zeros(n, dtype=h.dtype).at[ids].add(g)
    valid = in_range & (ids[0] == 0) & (ids[-1] == n - 1) & jnp.all(jnp.diff(ids) >= 0)
    valid &= jnp.all(total > 0) & jnp.all(jnp.diff(e.astype(h.dtype)) >= 0)
    valid &= jnp.isfinite(h).all(-1)
    valid &= jnp.all(jnp.isfinite(q) & (q >= 0) & (jnp.tril(q) == 0), axis=(-2, -1))

    i, j = jnp.triu_indices(e.size, 1)
    up = q[..., ids[i], ids[j]] * (g[j] / total[ids[j]])
    delta = h[..., j] - h[..., i]
    log_up = jnp.log(jnp.where(up > 0, up, 1.0))
    down = jnp.exp(jnp.where(up > 0, log_up + delta, -jnp.inf))
    out = jnp.zeros((*down.shape[:-1], e.size, e.size), dtype=down.dtype)
    out = out.at[..., i, j].set(up).at[..., j, i].set(down)
    valid &= jnp.isfinite(down).all(-1)
    return jnp.where(valid[..., None, None], out, jnp.nan)
