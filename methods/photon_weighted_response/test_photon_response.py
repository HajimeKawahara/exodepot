import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exojax.postproc.response import ipgauss_variable_sampling
from exojax.utils.constants import c
from numpy.testing import assert_allclose

from photon_response import response


x = np.linspace(-70, 70, 281)
grid = 2240 * np.exp(x / c)
z, quad = np.polynomial.legendre.leggauss(5)
nodes = 2240 * np.exp((np.array([-9, 0, 7])[:, None] + 1.5 * z) / c)
sigma = np.array([2.0, 3.0, 4.0])
velocity = np.array([-4.0, 6.0])
time = np.array([0.4, 0.6])
star = 1 - 0.89 * np.exp(-0.5 * ((x - velocity[:, None]) / 2.3) ** 2)
depth = 0.01 + 0.003 * np.exp(-0.5 * (x / 1.7) ** 2)


def direct(illumination, widths):
    # Two full-grid integrations per exposure, without the cached derivative.
    def flux(f, v):
        out = ipgauss_variable_sampling(
            jnp.asarray(nodes.ravel()),
            jnp.asarray(grid),
            jnp.asarray(f),
            jnp.repeat(widths, len(z)),
            v,
        )
        return np.asarray(out).reshape(nodes.shape) @ quad

    def counts(d):
        return sum(t * flux(f * d, v) for f, v, t in zip(illumination, velocity, time))

    return counts(depth) / counts(1.0)


@pytest.mark.parametrize(
    "illumination,widths", [(star, sigma), (np.ones_like(star), sigma * 1.2)]
)
def test_full_grid(illumination, widths):
    op = response(grid, nodes, quad, widths, velocity, time, illumination, batch=2)
    ref = direct(illumination, jnp.asarray(widths))
    assert_allclose(op.sample(depth), ref, rtol=0, atol=2e-13)
    assert_allclose(op.matrix() @ depth, ref, rtol=0, atol=2e-13)
    assert_allclose(
        op.sample(np.stack([depth, depth * 0 + 1])), [ref, np.ones(3)], rtol=0, atol=2e-13
    )
    h = np.array([1.0, -2.0, 0.5])
    grad = jax.grad(lambda d: h @ op.sample(d))(jnp.asarray(depth))
    assert_allclose(grad, op.matrix().T @ h, atol=1e-14)
    assert_allclose(grad @ depth, h @ ref, atol=2e-13)


def test_velocity_sign_and_width():
    op = response(grid, [[2240], [2240]], [1], [2, 4], [5], [1], np.ones((1, len(x))))
    assert_allclose(op.matrix() @ x, [5, 5], atol=1e-8)
    assert_allclose(op.matrix() @ (x - 5) ** 2, [4, 16], atol=1e-8)


def test_support_and_photons():
    with pytest.raises(ValueError, match="denominator"):
        response(grid, nodes, quad, sigma, velocity, time, np.zeros_like(star))
    with pytest.raises(ValueError, match="support"):
        response(grid, nodes, quad, sigma, velocity + 60, time, star)
    with pytest.raises(ValueError, match="positive"):
        response(grid, nodes, quad, -sigma, velocity, time, star)
    with pytest.raises(ValueError, match="log-spaced"):
        response(
            np.linspace(grid[0], grid[-1], len(grid)), nodes, quad, sigma, velocity, time, star
        )
