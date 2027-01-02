import jax
import jax.numpy as jnp
import numpy as np
import pytest

from methods.differentiable_gth.gth import populations
from methods.thermal_reverse.rates import collision_matrix, reverse_rate


def test_reverse_rate_direction_and_overflow():
    with jax.enable_x64():
        delta = np.log(3.0)
        inverse = jax.jit(reverse_rate)(
            jnp.array([2.0, 6.0]), jnp.array([delta, -delta])
        )
        np.testing.assert_allclose(inverse, [6.0, 2.0], rtol=1e-14)
        assert np.isnan(reverse_rate([-1, 0, 1], [0, np.inf, 1000])).all()


def test_inverse_and_slope():
    with jax.enable_x64():
        down = np.array([[1, 90], [4, 10]])
        y, dy = jax.jvp(
            lambda t: collision_matrix(down, t, [0, 3500], [2, 8]),
            (2000.0,),
            (1.0,),
        )
        u = 16 * np.exp(-1.75)
        np.testing.assert_allclose(y, [[0, u], [4, 0]], rtol=1e-12)
        np.testing.assert_allclose(dy, [[0, u * 3500 / 2000**2], [0, 0]], rtol=1e-12)


def test_small_boltzmann_factor_with_representable_rate():
    with jax.enable_x64():

        def upward(t):
            return collision_matrix([[0, 0], [1e40, 0]], t, [0, 780], [1, 1])[0, 1]

        value, slope = jax.jvp(upward, (1.0,), (1.0,))
        expected = np.exp(40 * np.log(10) - 780)
        np.testing.assert_allclose(value, expected, rtol=1e-12)
        np.testing.assert_allclose(slope, expected * 780, rtol=1e-12)
        np.testing.assert_allclose(jax.grad(upward)(1.0), expected * 780, rtol=1e-12)


def test_thermal_and_driven():
    with jax.enable_x64():
        t = np.array([1200, 3800, 7400])
        e = np.array([0, 1000, 1000, 7000])
        g = np.array([1, 2, 4, 7])
        d = np.tril(np.arange(16).reshape(4, 4), -1)
        q = jax.jit(collision_matrix)(d, t, e, g)
        pi = np.exp(-e / t[:, None]) * g
        pi /= pi.sum(axis=1, keepdims=True)
        a = pi[:, :, None] * q
        np.testing.assert_allclose(a, a.swapaxes(-2, -1), rtol=1e-12)
        solve = jax.vmap(populations, (0, None))
        np.testing.assert_allclose(solve(q, 1.0), pi, rtol=1e-12)
        assert (solve(q.at[:, 0, 3].add(100.0), 1.0)[:, 3] > pi[:, 3]).all()


def test_inputs():
    with jax.enable_x64():
        d = np.array([[[0, 0], [1, 0]], [[0, 0], [-1, 0]]])
        q = collision_matrix(d, 5000, [1, 2], [1, 2])
        assert np.isfinite(q[0]).all() and np.isnan(q[1]).all()
        for t, e in [(0, [1, 2]), (2, [2, 1])]:
            assert np.isnan(collision_matrix(d, t, e, [1, 1])).all()
        with pytest.raises(ValueError):
            collision_matrix(jnp.ones((2, 3)), 5000, [1, 2], [1, 2])


def test_broadcast():
    with jax.enable_x64():
        t = np.array([1000.0, 2000.0])
        down = np.zeros((3, 1, 2, 2))
        down[:, 0, 1, 0] = [1.0, 4.0, 0.0]
        m = collision_matrix(down, t, [100.0, 500.0], [4, 8])
        assert m.shape == (3, 2, 2, 2)
        np.testing.assert_allclose(
            m[:, :, 0, 1], down[:, :, 1, 0] * 2 * np.exp(-400 / t)
        )
        np.testing.assert_allclose(m[:, :, 1, 0], down[:, :, 1, 0].repeat(2, axis=1))
