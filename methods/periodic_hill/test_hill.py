import numpy as np
import pytest
from scipy.integrate import solve_ivp

from hill import orbit, stability


def cartesian(y):
    x, y, z, u, v, w = y
    k = 3. / (x*x + y*y + z*z)**1.5
    return [u, v, w, (3.-k)*x + 2.*v, -k*y - 2.*u, -(k+1.)*z]


@pytest.mark.parametrize("retro,radius", [(False, .4), (False, .53), (True, .7)])
def test_period_and_traces(retro, radius):
    f = orbit(radius, retrograde=retro)
    period, planar, vertical = stability(f)
    r, u, w = f(0.)
    initial = np.array([r, 0., 0., u, r*w, 0.])

    def flow(y):
        result = solve_ivp(lambda _, v: cartesian(v), (0., period), y,
                           method="DOP853", rtol=1.e-12, atol=1.e-14)
        assert result.success
        return result.y[:, -1]

    np.testing.assert_allclose(flow(initial), initial, atol=1.e-8)
    h = 2.e-7
    diag = np.array([(flow(initial+d)-flow(initial-d))[j] / (2.*h)
                     for j, d in enumerate(h * np.eye(6))])
    estimates = [diag[[0, 1, 3, 4]].sum() - 2., diag[[2, 5]].sum()]
    np.testing.assert_allclose(estimates, [planar, vertical], atol=2.e-6)
    assert (planar > 2.) == (not retro and radius > .5)


def test_jacobi_and_direction():
    angle = np.linspace(-4., 5., 501)
    for retro in (False, True):
        state = orbit(.3, retrograde=retro)
        r, u, omega = state(angle)
        integral = 6./r + 3.*(r*np.cos(angle))**2 - u*u - (r*omega)**2
        assert np.ptp(integral) < 1.e-8
        assert np.all((omega < 0.) == retro)
        np.testing.assert_allclose(state(np.pi/2.)[:2], [.3, 0.], atol=1.e-12)


def test_invalid():
    for r in (-1., 0., np.nan, 1.):
        with pytest.raises(ValueError):
            orbit(r)
