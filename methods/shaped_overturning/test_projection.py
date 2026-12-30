import numpy as np
import pytest
from scipy.integrate import quad

from methods.shaped_overturning.projection import project, radial_factor
from methods.spherical_overturning.flow import overturn


def shape(mu):
    return 1 + mu - mu**2, 1 - 2*mu


def test_divergence():
    edges = [1., 1.6, 2.5, 4.]
    rho = [3., 2., 1.]
    flow = overturn(edges, rho, [1., -2., 3.])
    for i, speed in enumerate(flow.speed):
        lo, hi = edges[i:i+2]
        for a, b in [(-1., .1), (-.3, .5), (.6, 1.)]:
            integral = quad(lambda m: radial_factor(m, *shape(m)), a, b)[0]
            faces = integral * (flow.flux[i+1] - flow.flux[i])
            def side(m):
                return .5 * rho[i] * speed * (hi**2-lo**2) * (1-m*m) * shape(m)[0]
            assert abs(faces + side(a) - side(b)) < 1e-13


@pytest.mark.parametrize("profile", [shape, lambda m: (1., 0.)])
def test_cartesian(profile):
    # Two segments of a displaced ray. Compare to Cartesian velocities
    # with the polar angle factor differentiated independently.
    axis = np.array([.8, 0., .6])
    limits = [(-.9, .2), (.2, 1.1)]
    a, c = project(1., *zip(*limits), .8, .6, profile, order=20)
    for i, (lo, hi) in enumerate(limits):
        def away(t):
            xyz = np.array([1., 0., t])
            r = np.linalg.norm(xyz)
            er = xyz / r
            m = er @ axis
            def flux(x):
                return (1-x*x) * profile(x)[0]
            q = -.5 * np.imag(flux(m + 1e-20j)) / 1e-20
            v = (5./r**2 - 3.) * q * er + 3. * profile(m)[0] * (m*er-axis)
            return -v[2]
        exact = quad(away, lo, hi)[0] / (hi - lo)
        np.testing.assert_allclose(3*a[i]+5*c[i], exact, atol=1e-12, rtol=0)


def test_geometry():
    assert project(0., 1., 1., 0., 1., shape) == pytest.approx((1., -1.))
    for b, k in [(0., 0.), (1., .9), (np.nan, 0.)]:
        with pytest.raises(ValueError):
            project(b, -1., 1., k, .6, shape)
