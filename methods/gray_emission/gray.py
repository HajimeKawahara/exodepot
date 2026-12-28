"""Factor column-dependent gray absorption out of layered thermal emission."""

import jax.numpy as jnp


def gas_basis(source, gas, mu, weight, *, cloud_top=False):
    """Return (ray * boundary, frequency) rows. Match cloud_top in gray_weights."""
    source, gas, mu, weight = map(jnp.asarray, (source, gas, mu, weight))
    if source.ndim != 2 or source.shape != gas.shape or mu.ndim != 1 or weight.shape != mu.shape:
        raise ValueError("Expected matching layer spectra and matching ray vectors.")
    tau = jnp.pad(gas.cumsum(0), ((1, 0), (0, 0)))
    ray = mu[:, None, None]
    area = (2 * mu * weight)[:, None, None]
    if cloud_top:
        # Gas above an opaque layer plus its attenuated source. Last row is clear.
        top = source * jnp.exp(-tau[:-1] / ray)
        emitted = -top * jnp.expm1(-gas / ray)
        above = jnp.pad(emitted.cumsum(1), ((0, 0), (1, 0), (0, 0)))
        rows = area * above.at[:, :-1].add(top)
    else:
        jumps = jnp.diff(source, axis=0, prepend=jnp.zeros_like(source[:1]),
                         append=jnp.zeros_like(source[:1]))
        rows = area * jumps * jnp.exp(-tau / ray)
    return rows.reshape(-1, source.shape[1])


def gray_weights(gray, mu, *, cloud_top=False):
    """Return (column, ray * boundary) weights. Match cloud_top in gas_basis."""
    gray, mu = map(jnp.asarray, (gray, mu))
    if gray.ndim != 2 or mu.ndim != 1:
        raise ValueError("Expected (column, layer) and (ray,) arrays.")
    tau = jnp.pad(gray.cumsum(1), ((0, 0), (1, 0)))
    weights = jnp.exp(-tau[:, None, :] / mu[:, None])
    if cloud_top:
        loss = -jnp.expm1(-gray[:, None, :] / mu[:, None])
        weights = jnp.concatenate((weights[..., :-1] * loss, weights[..., -1:]), axis=-1)
    return weights.reshape(len(gray), -1)
