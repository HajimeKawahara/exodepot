import numpy as np
import pytest

from path_integral import cooling_steps


def test_constant_and_linear():
    dt, dx = cooling_steps([7., 5., 1.], 2., [2., 4., 5.])
    np.testing.assert_allclose(dt, [1., 2.])
    np.testing.assert_allclose(dx, [3., 9.])
    # Speed equals loss, so the distance equals the energy drop.
    q = np.array([[1., 4.], [4., 1.]])
    dt, dx = cooling_steps([3., 0.], q, q)
    np.testing.assert_allclose(dt, np.log(4.))
    np.testing.assert_allclose(dx, 3.)


def test_against_quadrature():
    x, w = np.polynomial.legendre.leggauss(160)
    t = (x + 1.) * .5
    for q in (1.e-2, .5, .999, .9999, 1., 1.+1.e-10, 2., 100.):
        dt, dx = cooling_steps([2., 0.], [1., q], [7., .1])
        inv = 1. / (1. + t * (q - 1.))
        np.testing.assert_allclose(dt, w @ inv, rtol=1.e-12)
        np.testing.assert_allclose(dx, w @ (inv * (7. - 6.9*t)), rtol=1.e-12)


def test_wide_range():
    dt, dx = cooling_steps([1., 0.], [1.e-200, 1.e200], [1., 2.])
    np.testing.assert_allclose(dt * 1.e200, 400. * np.log(10.))
    np.testing.assert_allclose(dx * 1.e200, 400. * np.log(10.) + 1.)


def test_stall_and_padding():
    dt, dx = cooling_steps([4., 4., 2., 1.], [-1., 2., 0., -1.], 1.)
    for x in (dt, dx):
        np.testing.assert_array_equal(x, [0., np.inf, np.inf])


def test_invalid():
    for args in (([1.], 1., 1.), ([0., 1.], 1., 1.),
                 ([2., 1.], 1., 0.), ([2., 1.], np.nan, 1.)):
        with pytest.raises(ValueError):
            cooling_steps(*args)
