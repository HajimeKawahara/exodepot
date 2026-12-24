"""Small coupled NLTE problems with a prescribed radiation-to-rate model."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from methods.differentiable_gth.gth import populations
from methods.spherical_shell_transfer.spherical import spherical_shell_transfer


class Equilibrium(NamedTuple):
    population: jax.Array
    residual: jax.Array
    converged: jax.Array


def solve_nlte(rates, initial, *, tolerance=1e-10, iterations=24):
    """Solve closed multilevel statistical equilibrium including radiation feedback.

    initial is a positive (shell, level) array. Its row sums fix abundances.
    rates(population) must recompute radiation and return (shell, from, to)
    transition rates. Differentiate the converged residual at a nonsingular root.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Use JAX x64 for statistical equilibrium")
    initial = jnp.asarray(initial, dtype=jnp.float64)
    if initial.ndim != 2 or not initial.size or initial.shape[1] < 2:
        raise ValueError("Expected shells with at least two levels")
    total = initial.sum(axis=1)

    def ratios(p):
        return (jnp.log(p[:, 1:]) - jnp.log(p[:, :1])).ravel()

    def decode(x):
        logits = x.reshape(initial.shape[0], -1)
        return total[:, None] * jax.nn.softmax(
            jnp.pad(logits, ((0, 0), (1, 0))), axis=1
        )

    def residual(x):
        rate = rates(decode(x))
        if rate.shape != (*initial.shape, initial.shape[1]):
            raise ValueError("Expected rates indexed by shell, source and destination")
        target = jax.vmap(populations)(rate, total)
        return x - ratios(target)

    def norm(r):
        return jnp.max(jnp.abs(r))

    def newton(f, start):
        def step(state):
            i, x, r = state
            dx = jnp.linalg.solve(jax.jacfwd(f)(x), r)

            def shrink(trial):
                scale, error = trial
                return (scale > 1 / 256) & (~jnp.isfinite(error) | (error >= norm(r)))

            def retry(trial):
                scale = trial[0] / 2
                return scale, norm(f(x - scale * dx))

            scale, error = jax.lax.while_loop(shrink, retry, (1.0, norm(f(x - dx))))
            y = x - scale * dx
            return jnp.where(error < norm(r), i + 1, iterations), y, f(y)

        return jax.lax.while_loop(
            lambda state: (state[0] < iterations) & (norm(state[2]) > tolerance),
            step,
            (0, start, f(start)),
        )[1]

    def tangent(linear, rhs):
        return jnp.linalg.solve(jax.jacfwd(linear)(jnp.zeros_like(rhs)), rhs)

    x = jax.lax.custom_root(residual, ratios(initial), newton, tangent)
    error = norm(residual(x))
    p = decode(x)
    ok = (error <= tolerance) & (p > 0).all() & (initial > 0).all()
    return Equilibrium(jnp.where(ok, p, jnp.nan), error, ok)


def two_level_rates(p, paths, weights, left, right, strength, collisions, g=1.0):
    """Single frequency in photon occupation units. Spontaneous rate is one.

    Scalar strength converts density to inverse length. g is upper/lower degeneracy.
    collisions is a (shell, 2, 2) matrix in spontaneous-rate units.
    """
    if p.ndim != 2 or p.shape[1] != 2 or collisions.shape != (p.shape[0], 2, 2):
        raise ValueError("Supply two levels and one collision matrix per shell")
    if jnp.ndim(strength) or jnp.ndim(g):
        raise ValueError("Use scalar strength and degeneracy ratio")
    lower, upper = p[:, :1], p[:, 1:]
    field = spherical_shell_transfer(
        paths, strength * (g * lower - upper), strength * upper, left, right, weights
    )
    mean = field.mean_intensity[:, 0]
    return collisions.at[:, 0, 1].add(g * mean).at[:, 1, 0].add(1 + mean)
