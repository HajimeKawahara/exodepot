import numpy as np
import pytest

from methods.neutral_loading.loading import loading


def test_pressure_and_hydrostatic_mass():
    u = np.array([2., 4., 6.])
    h = np.array([7., 3., 1.])
    x = np.array([0., .6, 1.])
    s = np.array([5., 2., 1.])
    y = np.array([[.10], [.25]])
    a, ds = loading(u, x, y, 4.)
    expected = h * (u * (1 + x) + s)
    actual = (h / a) * (u * (1 + x + y) + a * (s + ds))
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), rtol=1e-14)
    assert (ds > 0).all()


def test_limits():
    assert loading(10., .4, 0., 4.) == (1., 0.)
    assert loading(2., 0., .3, 1.) == (1.3, 0.)
    assert loading(6., 0., .25, 4.) == (2., 2.25)
    assert loading(1., 0., 1e-21, 4.).extra == pytest.approx(3e-21, abs=1e-33)
    assert loading(1., 0., .1, .5).extra < 0


@pytest.mark.parametrize("args", [(0., 0., 0., 1.), (1., -1., .1, 4.),
                                  (1., 1., -.5, 1.), (1., 1., 2., 0.),
                                  (1., [0., np.nan], .1, 4.)])
def test_domain(args):
    with pytest.raises(ValueError):
        loading(*args)
