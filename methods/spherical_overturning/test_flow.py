import numpy as np
import pytest
from scipy.integrate import quad

from methods.spherical_overturning.flow import overturn


def test_caps():
    r = np.array([1., 1.2, 2., 4.])
    rho = np.array([3., 2., .25])
    u = np.array([3., -2., 1.])
    for closed in (False, True):
        flow = overturn(r, rho, u, close_base=closed)
        assert flow.flux[-1] == 0.
        if closed:
            assert abs(flow.flux[0]) < 1.e-14
            np.testing.assert_allclose(np.diff(flow.speed), np.diff(u))
        else:
            np.testing.assert_array_equal(flow.speed, u)
            np.testing.assert_allclose(flow.flux[0], -3.28)
        for i, (w, c) in enumerate(zip(flow.speed, flow.coefficient)):
            for x, f in zip(r[i:i+2], flow.flux[i:i+2]):
                np.testing.assert_allclose(x*x*rho[i]*(c/x**2-w), f, atol=1.e-13)
            for angle in (.4, 1.8):
                def through_face(x):
                    def flux(a):
                        return rho[i]*(c/x**2-w)*np.cos(a)*x*x*np.sin(a)
                    return quad(flux, 0., angle)[0]
                side = quad(lambda x: rho[i]*w*np.sin(angle)**2*x, r[i], r[i+1])[0]
                assert abs(through_face(r[i+1])-through_face(r[i])+side) < 1.e-13


def test_limits():
    f = overturn([2., 3.], [4.], [1.])
    np.testing.assert_array_equal(f.speed, [0.])
    for args in (([2., 1.], [1.], [0.]), ([1., 2.], [0.], [1.]),
                 ([1., 2.], [1.], [np.nan]), ([1., 2.], [1.], [1., 2.]),
                 ([1., 2.], [1.], [1j])):
        with pytest.raises(ValueError):
            overturn(*args)


def test_two_shells():
    f = overturn([1., 2., 3.], [5., 3.], [4., 2.])
    np.testing.assert_allclose(f.speed, [1., -1.])
    np.testing.assert_allclose(f.flux, [0., -15., 0.])
    np.testing.assert_allclose(f.coefficient, [1., -9.])
    shifted = overturn([1., 2., 3.], [5., 3.], [104., 102.])
    for x, y in zip(f, shifted):
        np.testing.assert_array_equal(x, y)
