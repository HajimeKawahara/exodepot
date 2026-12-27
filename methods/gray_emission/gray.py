"""Factor column-dependent gray absorption out of layered thermal emission."""

import jax.numpy as jnp


def gas_basis(source, gas, mu, weight):
    """Return (ray * boundary, frequency) rows, including both end terms."""
    source, gas, mu, weight = map(jnp.asarray, (source, gas, mu, weight))
    if source.ndim != 2 or source.shape != gas.shape or mu.ndim != 1 or weight.shape != mu.shape:
        raise ValueError("Expected matching layer spectra and matching ray vectors.")
    jumps = jnp.diff(source, axis=0, prepend=jnp.zeros_like(source[:1]),
                     append=jnp.zeros_like(source[:1]))
    tau = jnp.pad(gas.cumsum(0), ((1, 0), (0, 0)))
    rows = (2 * mu * weight)[:, None, None] * jumps * jnp.exp(-tau / mu[:, None, None])
    return rows.reshape(-1, source.shape[1])


def gray_weights(gray, mu):
    """Return (column, ray * boundary) transmission coefficients."""
    gray, mu = map(jnp.asarray, (gray, mu))
    if gray.ndim != 2 or mu.ndim != 1:
        raise ValueError("Expected (column, layer) and (ray,) arrays.")
    tau = jnp.pad(gray.cumsum(1), ((0, 0), (1, 0)))
    return jnp.exp(-tau[:, None, :] / mu[:, None]).reshape(len(gray), -1)
