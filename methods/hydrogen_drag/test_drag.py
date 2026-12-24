import numpy as np
import pytest
from scipy.optimize import brentq
from drag import K, MU, drag_heat, speed_limit


def test_reference():
    # Independent cgs evaluation, including a ten km/s relative speed.
    t, a, b, u = 6000., 4e10, 1e9, 1e6
    v = np.sqrt(u**2 + 8 * K * t / (np.pi * MU)) / 1e5
    momentum = MU * a * b * 2.13e-9 * v**.75 * u
    assert drag_heat(t, a, b, 10.) == pytest.approx(momentum * u, rel=2e-15)
    assert drag_heat(t, a, b, 0.) == drag_heat(t, 0., a, 3.) == 0.


def test_broadcast():
    a = np.array([[1e8], [1e10]])
    b = np.array([1e8, 1e9])
    rate = drag_heat(1000., a, b, 1.)
    np.testing.assert_allclose(rate / rate[0, 0], [[1, 10], [100, 1000]])
    np.testing.assert_allclose(drag_heat(1000., b, a, 1.), rate)


def test_inverse():
    t = np.array([500., 4000., 18000.])
    q = np.r_[0., np.geomspace(1e-13, 10, 40)][:, None]
    a, b = 1e12, 1e9
    u = speed_limit(t, a, b, q)
    assert np.all(np.diff(u, axis=0) > 0)
    np.testing.assert_allclose(drag_heat(t, a, b, u), np.broadcast_to(q, u.shape), rtol=1e-12)
    for x, y in zip(q[:, 0], u):
        for T, actual in zip(t, y):
            root = brentq(lambda z: drag_heat(T, a, b, z) - x, 0, 1000, xtol=1e-20)
            assert actual == pytest.approx(root, rel=1e-12, abs=0.)


def test_limits():
    for args in [(1., 1., 1., 0.), (0., 1., 1., 1.), (500., -1., 2., 1.),
                 (500., 1., 1., -1.), (500., 1., 1., np.nan)]:
        with pytest.raises(ValueError):
            drag_heat(*args)
    with pytest.raises(ValueError):
        speed_limit(500., 1., 0., 0.)
