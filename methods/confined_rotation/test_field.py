import numpy as np
import pytest

from methods.confined_rotation.field import rotation

pole = np.array([1., 0., 0.])
axis = np.array([0., 0., 1.])


def window(m):
    u = np.maximum(0., m + .2)
    return u**3, 3.*u**2, 6.*u


def test_limits():
    x = np.array([[1., .2, -.4], [0., 0., 1.], [-1., 2., 0.]])
    v, a = rotation(x, pole, axis, lambda m: (1.5, 0., 0.), x)
    np.testing.assert_allclose(v, 1.5 * np.cross(axis, x), atol=2.e-15)
    np.testing.assert_allclose(a, v, atol=2.e-15)
    edge = np.array([-.2, 0., np.sqrt(.96)])
    np.testing.assert_allclose(rotation(edge, pole, axis, window), 0., atol=1.e-15)
    np.testing.assert_array_equal(rotation(x[-1], pole, axis, window), 0.)


def test_flux_and_material_derivative():
    x = np.random.default_rng(948).normal(size=(96, 3))
    v = rotation(x, pole, axis, window)
    dx = v + [.7, .3, .8]
    q, a = rotation(x, pole, axis, window, dx)
    np.testing.assert_allclose(q, v)
    np.testing.assert_allclose((x*v).sum(-1), 0., atol=5.e-15)
    # Independent Cartesian differences including an added velocity.
    def finite(d):
        def f(t):
            return rotation(t, pole, axis, window)
        h = 3.e-6
        return (f(x+h*d) - f(x-h*d)) / (2.*h)
    np.testing.assert_allclose(finite(dx), a, rtol=0., atol=1.e-9)
    div = np.stack([finite(d) for d in np.eye(3)], axis=-1).trace(axis1=-1, axis2=-2)
    np.testing.assert_allclose(div, 0., atol=1.e-9)


def test_invalid():
    for x in ([0., 0., 0.], [1., 2.], [0., np.nan, 0.]):
        with pytest.raises(ValueError):
            rotation(x, pole, axis, window)
    with pytest.raises(ValueError):
        rotation(pole, pole, 2.*axis, window)
    with pytest.raises(ValueError):
        rotation(pole, axis, pole, lambda m: [0., 1., np.inf])
