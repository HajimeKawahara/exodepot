"""Thermal color checks at synthetic wavenumbers."""
import jax
import numpy as np
import pytest
from exojax.utils.constants import hcperk
from methods.planck_pair.thermal_pair import color, support


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def test_double_frequency():
    # For ratio 2 and exponent log(2), y = 3 x^2 / (1 + 2x).
    nu = [100., 200.]
    top = hcperk * nu[0] / np.log(2.)
    x, y, g, u = support(nu, top, [9/8, -1, 2, -2, 1], [-1, 1, -1, 1, 1])
    np.testing.assert_allclose(x, [.5, 0, 1, 0, 1], atol=1.e-12)
    np.testing.assert_allclose(y, 3*x**2/(1+2*x), atol=1.e-12)
    np.testing.assert_allclose(g, [.1875, 0, 1, 0, 2], atol=1.e-12)
    np.testing.assert_allclose(u, g, atol=1.e-12)


def test_dense_grid():
    rng = np.random.default_rng(39)
    a = rng.normal(size=(6, 1))
    b = rng.normal(size=7)
    for x0, ratio in [(.01, 3.2), (2., 1.2), (8., 4.)]:
        v = np.array([500., 500.*ratio])
        top = hcperk*v[0]/x0
        x, y, g, u = map(np.asarray, support(v, top, a, b))
        samples = np.linspace(0., 1., 5001)
        target = np.zeros_like(samples)
        z = np.log1p(np.expm1(x0)/samples[1:])
        target[1:] = np.expm1(x0*ratio)/np.expm1(z*ratio)
        np.testing.assert_allclose(color(samples, v, top), target, atol=1.e-12)
        np.testing.assert_allclose(y, color(x, v, top), atol=1.e-12)
        dense = (a[..., None]*samples + b[..., None]*target).max(axis=-1)
        assert np.all(dense <= u+1.e-12)
        assert np.all(g >= dense-1.e-12)
        assert np.all((0. <= u-g) & (u-g < 1.e-11))


def test_bad_inputs():
    for v, T in [([0., 100.], 2.), ([5., 5.], 100.), ([1., 2.], -1.), ([1., 2.], .001)]:
        with pytest.raises(ValueError):
            support(v, T, 1., 1.)
    with pytest.raises(ValueError):
        support([1., 2.], 100., np.nan, 1.)
    with jax.enable_x64(False), pytest.raises(ValueError):
        support([1., 2.], 100., 1., 1.)
