import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gth import populations


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


def test_general_rate_solution_and_gradient():
    base = jnp.array([[0.0, 3.0, 0.2], [2.0, 0.0, 4.0], [1.0, 5.0, 0.0]])

    def solve(parameter):
        rates = base.at[0, 2].set(jnp.exp(parameter))
        return populations(rates, 8.0)

    result = solve(0.0)
    rate = base.at[0, 2].set(1.0)
    residual = result @ rate - result * rate.sum(axis=1)
    np.testing.assert_allclose(residual, 0.0, atol=1e-13)
    np.testing.assert_allclose(jnp.sum(result), 8.0, rtol=1e-14)
    derivative = jax.jacfwd(solve)(0.0)
    finite = (solve(1e-4) - solve(-1e-4)) / 2e-4
    np.testing.assert_allclose(derivative, finite, rtol=3e-8, atol=1e-12)


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (2, 1, 0)])
def test_stiff_rate_derivatives_match_independent_three_state_tree_formula(order):
    rate = jnp.array([[0.0, 1e-12, 1e6], [1e-14, 0.0, 1e-20], [1e9, 1e-20, 0.0]])
    order = jnp.asarray(order)
    rate = rate[order[:, None], order[None, :]]
    direction = jnp.asarray(np.random.default_rng(1).normal(size=(3, 3)))
    weight = jnp.array([0.17, 1.17, 2.17])

    def exact(parameter):
        a = rate * jnp.exp(parameter * direction)
        tree = jnp.array(
            [
                a[1, 0] * a[2, 0] + a[1, 0] * a[2, 1] + a[1, 2] * a[2, 0],
                a[0, 1] * a[2, 1] + a[0, 1] * a[2, 0] + a[0, 2] * a[2, 1],
                a[0, 2] * a[1, 2] + a[0, 1] * a[1, 2] + a[0, 2] * a[1, 0],
            ]
        )
        return jnp.exp(0.2 * parameter) * tree / tree.sum()

    def solve(parameter):
        return populations(
            rate * jnp.exp(parameter * direction), jnp.exp(0.2 * parameter)
        )

    value, tangent = jax.jvp(solve, (0.0,), (1.0,))
    expected, expected_tangent = jax.jvp(exact, (0.0,), (1.0,))
    reverse = jax.jit(jax.grad(lambda parameter: jnp.dot(solve(parameter), weight)))(
        0.0
    )
    np.testing.assert_allclose(value, expected, rtol=2e-14)
    np.testing.assert_allclose(tangent, expected_tangent, rtol=2e-13)
    np.testing.assert_allclose(reverse, expected_tangent @ weight, rtol=2e-13)


def test_population_tangent_and_transpose_preserve_weak_levels_and_density():
    upward = jnp.array([1e-20, 1e-8, 1e4])
    downward = jnp.array([1e12, 1e-3, 1e-2])
    exponent = jnp.array([0.3, -0.7, 1.1])

    def rates(parameter):
        rate = jnp.zeros((4, 4))
        rate = rate.at[0, 1:].set(upward * jnp.exp(parameter[0] * exponent))
        return rate.at[1:, 0].set(downward)

    def exact(parameter):
        relative = jnp.r_[1.0, upward / downward * jnp.exp(parameter[0] * exponent)]
        return jnp.exp(parameter[1]) * relative / relative.sum()

    def solve(parameter):
        return populations(rates(parameter), jnp.exp(parameter[1]))

    parameter, direction = jnp.array([0.2, 0.3]), jnp.array([1.0, 0.17])
    value, tangent = jax.jvp(solve, (parameter,), (direction,))
    expected, expected_tangent = jax.jvp(exact, (parameter,), (direction,))
    np.testing.assert_allclose(value, expected, rtol=2e-14)
    np.testing.assert_allclose(tangent, expected_tangent, rtol=2e-13)
    # A logarithmic sensitivity gives the tiny population a full test weight.
    weight = jnp.array([0.2, 1.0, -0.3, 0.7]) / expected
    reverse = jax.grad(lambda p: solve(p) @ weight)(parameter)
    exact_reverse = jax.grad(lambda p: exact(p) @ weight)(parameter)
    np.testing.assert_allclose(reverse, exact_reverse, rtol=2e-13)
    np.testing.assert_allclose(reverse @ direction, tangent @ weight, rtol=2e-13)
    step = 1e-5
    finite = (
        solve(parameter + step * direction) - solve(parameter - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(finite / expected, tangent / expected, rtol=1e-8)


def test_disconnected_or_invalid():
    for rate in [
        jnp.zeros((2, 2)),
        jnp.array([[0.0, 1.0], [0.0, 0.0]]),
        jnp.array([[0.0, -1.0], [2.0, 0.0]]),
    ]:
        assert np.isnan(populations(rate, 1.0)).all()
