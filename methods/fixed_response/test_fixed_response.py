import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exojax.postproc.response import ipgauss_sampling
from exojax.utils.constants import c
from fixed_response import response_matrix
from methods.gray_emission.gray import gas_basis, gray_weights

grid = 2240 * np.exp(np.arange(-65, 65) * 0.5 / c)
target = grid[94:26:-4]
velocity = np.arange(-16, 17) * 0.5
beta = 1.5


def test_sampling():
    # Include a partial batch of unit vectors and descending output samples.
    spectra = np.random.default_rng(43).normal(size=(5, grid.size))
    kernel = np.exp(-0.5 * (velocity / beta) ** 2)
    kernel /= kernel.sum()
    blurred = np.convolve(spectra[0], kernel, "same")
    # NumPy rounds the shifted coordinate before subtracting the lower knot.
    # XLA can fuse the operations. Bound a one-ulp shift by the steepest slope.
    rounding = np.spacing(grid[-1]) * np.max(np.abs(np.diff(blurred) / np.diff(grid)))
    for rv in (-3.2, 2.3):
        matrix = response_matrix(target, grid, beta, rv, velocity)
        assert matrix.shape == (grid.size, target.size)
        direct = jax.vmap(lambda f: ipgauss_sampling(target, grid, f, beta, rv, velocity))
        np.testing.assert_allclose(spectra @ matrix, direct(spectra), rtol=0, atol=2e-13)
        expected = np.interp(target * (1 + rv / c), grid, blurred)
        np.testing.assert_allclose(spectra[0] @ matrix, expected, rtol=0, atol=2e-13 + rounding)

    edge = grid[[0, 65, -1]]
    matrix = response_matrix(edge, grid, beta, 0., velocity)
    half = (1 + kernel[len(kernel) // 2]) / 2
    np.testing.assert_allclose(matrix.sum(axis=0), [half, 1., half], rtol=0, atol=2e-13)


def test_emission_gradients():
    rng = np.random.default_rng(92)
    args = rng.random((4, grid.size)), rng.random((4, grid.size)), rng.random((6, 4))
    mu, w = np.polynomial.legendre.leggauss(3)
    mu, w = (1 + mu) / 2, w / 2
    matrix = response_matrix(target, grid, beta, 2.3, velocity)
    direct = jax.vmap(lambda f: ipgauss_sampling(target, grid, f, beta, 2.3, velocity))
    weights = rng.normal(size=(6, target.size))

    def score(source, gas, gray, cached):
        b = gas_basis(source, gas, mu, w)
        a = gray_weights(gray, mu)
        flux = a @ (b @ matrix) if cached else direct(a @ b)
        return jnp.sum(weights * flux**2), flux

    evaluate = jax.value_and_grad(score, (0, 1, 2), has_aux=True)
    ref = jax.tree.leaves(evaluate(*args, False))
    got = jax.tree.leaves(evaluate(*args, True))
    for actual, expected in zip(got, ref, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="increasing"):
        response_matrix(target, grid[::-1], beta, 0., velocity)
    with pytest.raises(ValueError, match="log-spaced"):
        response_matrix(target, np.linspace(grid[0], grid[-1], grid.size), beta, 0., velocity)
    with pytest.raises(ValueError, match="inside"):
        response_matrix(target, grid, beta, 100., velocity)
    with pytest.raises(ValueError, match="beta"):
        response_matrix(target, grid, 0., 0., velocity)
    with pytest.raises(ValueError, match="centered"):
        response_matrix(target, grid, beta, 0., velocity[1:])
    with pytest.raises(ValueError, match="spacing"):
        response_matrix(target, grid, beta, 0., 2 * velocity)
