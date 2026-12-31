import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from backlit import backlit_sum


@pytest.mark.parametrize("nt,nm", [(1, 1), (1, 4), (3, 4)])
def test_interpolated(nt, nm):
    r = np.random.default_rng(nt + nm)
    t, m = np.linspace(4., 9., nt), np.linspace(0., 1., nm)
    w = r.random(6)
    a = r.uniform(t[0], t[-1], len(w))
    b = r.uniform(m[0], m[-1], len(w))
    a[[0, -1]], b[[0, -1]] = t[[0, -1]], m[[0, -1]]
    src = r.random((2, nt, nm, 15))
    g = r.random((6, 2, 10))
    s = np.array([-3., 0., -.25, -.5, -1.24, -2.])
    h = np.array([1., -1., .25, .125, -25., 13.])
    out = backlit_sum(src, t, m, g, w, a, b, s, h, start=0., size=9, step=.5)
    y = np.zeros_like(out)
    x = np.arange(9) * .5
    for j in range(2):
        f = RegularGridInterpolator((t, m, .5 * np.arange(15)), src[j])
        for i in range(len(w)):
            v = np.interp(x - h[i], .5 * np.arange(10), g[i, j], left=0., right=0.)
            y[j] += w[i] * v * f((a[i], b[i], x - s[i]))
    np.testing.assert_allclose(out, y, atol=2e-14, rtol=0.)


def test_distinct_rays():
    # Opposite displacements align the first peak with the first absorber.
    f = np.zeros((1, 1, 1, 9))
    f[0, 0, 0, 4] = 2
    g = np.zeros((2, 1, 5))
    g[:, 0, 4] = .5
    u = [1, 1]
    y = backlit_sum(f, [1], [1], g, [2, 3], u, u, [-3, -5], [-3, -3],
                    start=-2, size=5, step=1.)
    np.testing.assert_array_equal(y, [[0, 0, 0, 2, 0]])


def test_limits():
    v = [np.ones((1, 1, 1, 3)), [4], [1], np.ones((1, 1, 3)), [1], [4], [1], [0], [0]]
    for j, case in [(2, [1, 1]), (4, [1, 1]), (5, [3]), (6, [np.nan]),
                    (7, [-.25]), (7, [.25]), (0, np.ones((1, 1, 2, 3)))]:
        y = v.copy()
        y[j] = case
        with pytest.raises(ValueError):
            backlit_sum(*y, start=0., size=3, step=1.)
