import numpy as np
import pytest

from methods.meridional_acceleration.cell import motion


def test_cartesian_derivative():
    # Polynomial weight h = 1 + mu - mu**2. Use a Cartesian streamline
    # derivative to test both changes in speed and turns of the basis.
    r = np.array([0.7, 1.3, 2.5, 4.0])
    u = np.array([-0.7, 0., 1.1, -0.8])
    c = np.array([0.2, 1.3, -1., 2.])
    m = np.array([-.89, -.17, 0., .67])
    s = np.sqrt(1. - m*m)
    er = np.stack([m, s])
    et = np.stack([-s, m])

    def cartesian(x):
        z = np.sqrt(np.sum(x*x, axis=0))
        a, b = x/z
        vr = (c/z**2 - u) * (-.5 + 2*a + 1.5*a**2 - 2*a**3)
        vt = u * b * (1 + a - a**2)
        return np.stack([vr*a - vt*b, vr*b + vt*a])

    out = motion(r, m, u, c, 1+m-m*m, 1-2*m, -2.)
    x = r*er
    v = cartesian(x)
    accel = cartesian(x + 1.e-20j*v).imag / 1.e-20
    np.testing.assert_allclose(er*out.radial + et*out.polar, v, atol=1.e-13, rtol=0.)
    pred = er*out.radial_acceleration + et*out.polar_acceleration
    np.testing.assert_allclose(pred, accel, atol=1.e-13, rtol=0.)


def test_uniform_and_polar_limits():
    m = np.linspace(-1., 1., 19)
    out = motion(1.5, m, -3., 0., 1., 0., 0.)
    np.testing.assert_allclose(out[2:], 0., atol=1.e-13)
    out = motion(2., [-1., 1.], 0., 8., 1., 0., 0.)
    np.testing.assert_array_equal(out.radial_acceleration, [-4., -4.])
    np.testing.assert_array_equal(out.polar_acceleration, [0., 0.])


def test_inputs():
    for r, m in [(0., .4), (1., -1.1), (1., np.nan), (1.j, 1.)]:
        with pytest.raises(ValueError):
            motion(r, m, 1., 0., 1., 0., 0.)
