import numpy as np
import pytest

from disk import disk
from methods.roche_projection.roche import project_roche


def test_sphere_and_pole():
    for spin, rot in [([0, .8, .6], 0.), ([0, 0, 1], .4)]:
        x, y, w = disk(spin, rot, 16, 32)
        assert np.min(w) > 0
        np.testing.assert_allclose([w.sum(), w @ (x*x), w @ (y*y), w @ (x*y)],
                                   [1, .25, .25, 0], atol=2e-14, rtol=0)
        if rot == 0:
            p = project_roche(x, y, spin, rot)
            np.testing.assert_allclose(w @ p.mu, 2/3, atol=2e-14, rtol=0)


def test_edge_on_area():
    # For an equatorial observer the apparent boundary follows the meridian.
    # Integrate the projected thickness as a function of cylindrical radius.
    for rot in [.12, .4]:
        z, h = np.polynomial.legendre.leggauss(80)
        t = np.pi/4 * (z+1)
        r = np.sin(t)
        depth = np.sqrt((1 + rot/2 * (1-r*r))**-2 - r*r)
        actual = disk([0, 1, 0], rot, 24, 128)[2].sum()
        np.testing.assert_allclose(actual, h @ (depth*np.cos(t)), atol=5e-13, rtol=0)


def test_tilted_moments():
    def moments(axis, n):
        x, y, w = disk(axis, .34, n, 4*n)
        p = project_roche(x, y, axis, .34)
        assert p.visible.all() and np.min(w) > 0
        return w @ np.array([w*0+1, p.mu, p.mu**2, p.gravity, p.redshift**2]).T
    a = moments([.8, 0, .6], 32)
    np.testing.assert_allclose(a, moments([.48, .64, .6], 56), atol=3e-12, rtol=0)


def test_invalid():
    for n, m in [(0, 16), (4, 8), (4, 16.)]:
        with pytest.raises(ValueError):
            disk([0, 1, 0], .2, n, m)
