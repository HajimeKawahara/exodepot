import numpy as np
import pytest
from scipy.integrate import quad

from methods.continuous_overturning.continuous import ContinuousFlow


def test_pressure_flux_and_continuity():
    r = np.array([1., 1.1, 1.4, 1.7, 2.])
    density = np.array([3., 2., 1.3, .8])
    speed = [2., -1., .5, -.4, 1.]
    f = ContinuousFlow(r, density, speed)
    rho, radial, polar = f.state(r)
    np.testing.assert_allclose(polar + f.offset, speed, atol=1.e-14)
    np.testing.assert_allclose(radial[[0, -1]], 0., atol=1.e-14)
    for k, (a, b) in enumerate(zip(r, r[1:])):
        drop = quad(lambda x: f.state(x)[0]/x**2, a, b)[0]
        np.testing.assert_allclose(drop, density[k]*(1./a-1./b), atol=1.e-14, rtol=0.)
        change = quad(lambda x: 2*x*f.state(x)[0]*f.state(x)[2], a, b)[0]
        np.testing.assert_allclose(change, f.flux[k]-f.flux[k+1], atol=1.e-13, rtol=0.)
    v = r[1:-1]
    np.testing.assert_allclose(f.state(v-1.e-14), f.state(v+1.e-14), atol=1.e-12, rtol=0.)


def test_cartesian_acceleration():
    f = ContinuousFlow([1., 1.2, 1.7, 2.], [1., .8, .5], [0., -.2, 1., .4])

    def cart(x):
        r = np.linalg.norm(x, axis=0)
        m, s = x/r
        _, a, b = f.state(r)
        vr = a * (1.5*m*m + m - .5)
        vt = b * s * (1.+m)
        return np.array([m*vr-s*vt, s*vr+m*vt])

    r = np.array([1.03, 1.16, 1.45, 1.88])
    m = np.array([.02, -.21, .4, .8])
    s = np.sqrt(1.-m*m)
    er, et = np.stack([m, s]), np.stack([-s, m])
    x = r*er
    v = cart(x)
    vr, vt, ar, at = f.motion(r, m, 1.+m, 1., 0.)
    np.testing.assert_allclose(v, vr*er+vt*et, atol=1.e-14)
    a = (cart(x+1.e-5*v)-cart(x-1.e-5*v))/2.e-5
    np.testing.assert_allclose(ar*er+at*et, a, atol=1.e-9, rtol=0.)


def test_inputs():
    f = ContinuousFlow([1., 1.1], [1.], [2., 2.])
    assert f.state(1.05)[1:] == (0., 0.)
    for args in [([2., 1.], [3.], [1., 2.]), ([1., 2.], [-1.], [0., 0.]),
                 ([1., 1.1, 2.], [1.e8, 1.], [1., 2., 3.])]:
        with pytest.raises(ValueError):
            ContinuousFlow(*args)
    for r in (.1, 2., np.nan, 1j):
        with pytest.raises(ValueError):
            f.state(r)
