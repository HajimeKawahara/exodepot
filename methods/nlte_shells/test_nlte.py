from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from methods.nlte_shells.nlte import solve_nlte, two_level_rates
from methods.spherical_shell_transfer.spherical import spherical_shell_paths


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def model(left, right):
    paths = spherical_shell_paths(
        jnp.array([3.0, 2.0, 1.0]), jnp.array([0.0, 1.5, 2.5])
    )
    boundaries = jnp.ones((3, 1))
    collisions = jnp.tile(jnp.array([[0.0, 0.2], [0.4, 0.0]]), (2, 1, 1))
    return partial(
        two_level_rates,
        paths=paths,
        weights=jnp.array([2.0, 1.0, 1.0]),
        left=left * boundaries,
        right=right * boundaries,
        strength=2.0,
        collisions=collisions,
    )


def test_cavity_and_failed_iteration():
    # Occupation 1 sets upward/downward ratio 1/2, also for the collisions.
    initial = jnp.ones((2, 2))
    solution = solve_nlte(model(1.0, 1.0), initial)
    assert solution.converged
    np.testing.assert_allclose(solution.population, [[4 / 3, 2 / 3]] * 2, rtol=1e-9)
    failed = solve_nlte(model(1.0, 1.0), initial, iterations=0)
    assert not failed.converged
    assert np.isnan(failed.population).all()


def test_coupled_root_and_boundary_derivative():
    def solve(left):
        return solve_nlte(model(left, 0.0), jnp.ones((2, 2))).population

    p = solve(0.8)
    rates = model(0.8, 0.0)(p)
    # Check the actual rate equations after recomputing the radiation.
    np.testing.assert_allclose(p.sum(axis=1), 2.0, atol=1e-13)
    np.testing.assert_allclose(
        p[:, 0] * rates[:, 0, 1], p[:, 1] * rates[:, 1, 0], rtol=2e-10
    )
    assert abs(p[0, 1] - p[1, 1]) > 0.01
    h = 1e-4
    fd = (solve(0.8 + h) - solve(0.8 - h)) / (2 * h)
    np.testing.assert_allclose(jax.jacfwd(solve)(0.8), fd, atol=1e-8)
    np.testing.assert_allclose(
        jax.grad(lambda x: solve(x)[0, 1])(0.8), fd[0, 1], atol=1e-8
    )
