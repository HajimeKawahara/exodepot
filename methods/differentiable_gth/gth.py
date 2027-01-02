"""Closed rate networks with a differentiable GTH elimination."""

import jax
import jax.numpy as jnp


@jax.jit
def populations(total_rate, species_density):
    """Solve closed local statistical equilibrium by GTH, rates [from,to].

    Grassmann, Taksar & Heyman (1985), Operations Research 33, 1107.
    Irreducible nonnegative rates are required. External ionization
    sources and sinks are excluded. The JVP linearizes the same
    positive elimination using its final pivot factors. Its transpose
    needs O(N^2) storage, without a cancellation-prone signed balance solve.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Enable JAX x64 for the rate solve")
    rate = jnp.asarray(total_rate, dtype=jnp.float64)
    density = jnp.asarray(species_density, dtype=jnp.float64)
    if (
        rate.ndim != 2
        or not rate.size
        or rate.shape[0] != rate.shape[1]
        or density.ndim
    ):
        raise ValueError("Supply a nonempty square rate matrix and one density")
    p = _gth_populations(rate, density)
    valid = (
        jnp.all(jnp.isfinite(rate) & (rate >= 0))
        & jnp.all(jnp.diag(rate) == 0)
        & jnp.isfinite(density)
        & (density > 0)
        & jnp.all(jnp.isfinite(p) & (p > 0))
    )
    return jnp.where(valid, p, jnp.nan)


def _pivot_update(active, column, row, reciprocal):
    # Mask before multiplying so inactive entries cannot overflow in the transpose.
    column = jnp.where(active, column, 0.0)[:, None]
    row = jnp.where(active, row, 0.0)
    # For c*r/loss, scale down the larger rate or scale up the smaller one.
    scale_column = (column > row) == (reciprocal < 1.0)
    first = jnp.where(scale_column, column, row)
    second = jnp.where(scale_column, row, column)
    return (first * reciprocal) * second


def _gth_factors(rate):
    """Retain each pivot row/column after its last update."""
    size = rate.shape[0]
    indices = jnp.arange(size)

    def eliminate(step, state):
        reduced, inverse = state
        current = size - 1 - step
        active = indices < current
        row, column = reduced[current, :], reduced[:, current]
        reciprocal = 1 / jnp.sum(jnp.where(active, row, 0.0))
        update = _pivot_update(active, column, row, reciprocal)
        return reduced + update, inverse.at[current].set(reciprocal)

    return jax.lax.fori_loop(0, size - 1, eliminate, (rate, jnp.ones(size)))


def _gth_relative_population(reduced, inverse):
    indices = jnp.arange(len(inverse))

    def substitute(current, values):
        incoming = jnp.sum(
            jnp.where(indices < current, values * reduced[:, current], 0.0)
        )
        return values.at[current].set(inverse[current] * incoming)

    return jax.lax.fori_loop(
        1, len(inverse), substitute, jnp.zeros(len(inverse)).at[0].set(1.0)
    )


def _normalize_populations(relative, density):
    return density * relative / relative.sum()


@jax.custom_jvp
def _gth_populations(rate, density):
    off = rate - jnp.diag(jnp.diag(rate))
    return _normalize_populations(_gth_relative_population(*_gth_factors(off)), density)


@_gth_populations.defjvp
def _gth_populations_jvp(primals, tangents):
    rate, density = primals
    change, density_change = tangents
    off = rate - jnp.diag(jnp.diag(rate))
    change = change - jnp.diag(jnp.diag(change))
    reduced, inverse = _gth_factors(off)
    relative = _gth_relative_population(reduced, inverse)
    size = len(inverse)
    indices = jnp.arange(size)

    def eliminate_tangent(step, state):
        derivative, inverse_derivative = state
        current = size - 1 - step
        active = indices < current
        # Later pivots update only smaller indices: these final factors are
        # exactly the primal row and column used at this elimination step.
        row, column = reduced[current, :], reduced[:, current]
        row_change, column_change = derivative[current, :], derivative[:, current]
        reciprocal = inverse[current]
        loss_change = jnp.sum(jnp.where(active, row_change, 0.0))
        # Use the relative change in loss to avoid squaring the reciprocal.
        reciprocal_change = -(loss_change * reciprocal) * reciprocal
        _, update_change = jax.jvp(
            lambda c, r, s: _pivot_update(active, c, r, s),
            (column, row, reciprocal),
            (column_change, row_change, reciprocal_change),
        )
        inverse_derivative = inverse_derivative.at[current].set(reciprocal_change)
        return derivative + update_change, inverse_derivative

    # Recompute per-pivot coefficient products in the transpose. Saving their
    # full outer products would otherwise reintroduce O(N^3) storage.
    reduced_change, inverse_change = jax.lax.fori_loop(
        0,
        size - 1,
        jax.checkpoint(eliminate_tangent, prevent_cse=False),
        (change, jnp.zeros(size)),
    )

    def substitute_tangent(current, derivative):
        def update(values, column, reciprocal):
            incoming = jnp.sum(jnp.where(indices < current, values * column, 0.0))
            return reciprocal * incoming

        _, result = jax.jvp(
            update,
            (relative, reduced[:, current], inverse[current]),
            (derivative, reduced_change[:, current], inverse_change[current]),
        )
        return derivative.at[current].set(result)

    relative_change = jax.lax.fori_loop(
        1, size, jax.checkpoint(substitute_tangent, prevent_cse=False), jnp.zeros(size)
    )
    return jax.jvp(
        _normalize_populations, (relative, density), (relative_change, density_change)
    )
