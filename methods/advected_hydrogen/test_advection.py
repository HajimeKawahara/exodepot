"""Synthetic examples for a prescribed flow. No atmospheric data."""
import jax
import numpy as np
import pytest

from methods.advected_hydrogen.advection import balance
from methods.ionization_equilibrium.ionization import RateCoefficients


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


def single():
    z = np.zeros((2, 1))
    m = z[:, :, None]
    return np.array([1e12, 2e12]), RateCoefficients(m, m, z + 0.2, z + 1e-12, z, z)


def test_uncoupled_quadratic_and_cell_order():
    n, rates = single()
    local = balance(n, rates, np.zeros((2, 2)))
    a = 1e-12 * n
    electron = (np.sqrt(0.04 + 0.8 * a) - 0.2) / (2 * a)
    np.testing.assert_allclose(local.bound[:, 0], 1.0 - electron, rtol=1e-11)
    q = np.array([[-0.3, 0.3], [0.1, -0.1]])
    x = balance(n, rates, q).bound[:, 0]
    rev = balance(n[::-1], rates, q[::-1, ::-1]).bound[:, 0]
    np.testing.assert_allclose(rev[::-1], x, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a * (1 - x) ** 2 - 0.2 * x + q @ x, 0, atol=1e-10)
    assert x[0] > local.bound[0, 0] and x[1] < local.bound[1, 0]


def test_three_cell_cycle_with_known_populations():
    n = np.array([1e12, 1.5e12, 1.1e12])
    x = np.array([[0.3, 0.12], [0.26, 0.20], [0.36, 0.19]])
    q = np.array([[-0.13, 0.13, 0], [0, -0.12, 0.12], [0.07, 0, -0.07]])
    a = np.tile([[0.0, 0.23], [0.17, 0.0]], (3, 1, 1))
    b = np.tile([[0.0, 1e-13], [3e-13, 0.0]], (3, 1, 1))
    p = 1.0 - x.sum(1)
    ne = n * p
    alpha = np.full_like(x, 1e-12)
    ion = np.full_like(x, 3e-14)
    three = np.full_like(x, 2e-25)
    # Manufacture photoionization rates from explicit incoming and outgoing currents.
    jump = a[:, 0, 1] + b[:, 0, 1] * ne
    back = a[:, 1, 0] + b[:, 1, 0] * ne
    flow = x[:, 0] * jump - x[:, 1] * back
    net = np.c_[-flow, flow] + q @ x + (p * ne)[:, None] * (alpha + ne[:, None] * three)
    photo = net / x - ion * ne[:, None]
    rates = RateCoefficients(a, b, photo, alpha, ion, three)
    out = balance(n, rates, q, tol=1e-11)
    np.testing.assert_allclose(out.bound, x, rtol=1e-10, atol=0)
    assert out.correction < 1e-11 and out.residual < 1e-11


def test_input_and_convergence_guards():
    n, rates = single()
    for bad in [np.eye(2), [[1, -1], [0, 0]], [[0, 0]], np.full((2, 2), np.nan)]:
        with pytest.raises(ValueError):
            balance(n, rates, bad)
    with pytest.raises(ArithmeticError):
        balance(n, rates, [[-1, 1], [0, 0]], maxiter=0)


def test_uniform_fractions_with_one_way_transport():
    _, rates = single()
    out = balance([1e12, 1e12], rates, [[0, 0], [2, -2]])
    np.testing.assert_allclose(out.bound, out.local, atol=1e-12, rtol=0)
    assert out.iterations == 0
