"""Log sensitivities that keep each reversible rate ratio fixed."""

import jax
import jax.numpy as jnp
import numpy as np


def paired_rates(rates, groups, log_scales):
    """Multiply both directions of each pair in a group by the same factor.

    rates uses [..., from, to]. groups is a static list of lists of (i, j)
    pairs. Log scales add when a pair occurs in different groups.
    """
    rates = jnp.asarray(rates)
    if rates.ndim < 2 or rates.shape[-2] != rates.shape[-1]:
        raise ValueError("Expected square transition matrices")
    n = rates.shape[-1]
    selectors = np.zeros((len(groups), n, n), dtype=bool)
    for k, group in enumerate(groups):
        for i, j in group:
            if not (0 <= i < n and 0 <= j < n) or i == j:
                raise ValueError("Use distinct level indices within the rate matrix")
            selectors[k, i, j] = selectors[k, j, i] = True
    if jnp.shape(log_scales) != (len(groups),):
        raise ValueError("Supply one log scale per group")
    factors = jnp.einsum("k,kij->ij", jnp.asarray(log_scales), jnp.asarray(selectors))
    return rates * jnp.exp(factors)


def response(observable, rates, groups):
    """Differentiate the caller's full observable, one output column per group."""

    def evaluate(x):
        return observable(paired_rates(rates, groups, x))

    return jax.jacfwd(evaluate)(jnp.zeros(len(groups)))
