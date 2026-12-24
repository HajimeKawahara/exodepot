import numpy as np
import pytest
from valley import bracket, depth


def verify(y, a, exact):
    lo, hi, w, b = bracket(y, a)
    assert lo == b.min() and lo <= exact+1.e-9 and hi >= exact-1.e-9
    assert np.linalg.norm(w) <= 1.+1.e-13
    np.testing.assert_allclose(hi, depth(y+a@w), atol=1.e-12)
    assert hi-lo < 1.e-6


def test_three_points():
    rng = np.random.default_rng(932)
    for _ in range(30):
        y = rng.normal(size=3)+[1., -3., 2.]
        a = rng.normal(size=(3, 4))
        z = y-y[1]-np.linalg.norm(a-a[1], axis=1)
        verify(y, a, max(0., min(z[0], z[2])))


def test_line_search():
    # All possible breakpoints of the piecewise linear valley function.
    rng = np.random.default_rng(47)
    for _ in range(16):
        y = rng.normal(size=7)
        a = rng.normal(size=7)
        dy = np.subtract.outer(y, y).ravel()
        da = np.subtract.outer(a, a).ravel()
        u = np.subtract.outer(dy, dy)
        v = np.subtract.outer(da, da)
        t = -u[v != 0]/v[v != 0]
        z = np.r_[-1., 1., t[np.abs(t) <= 1.]]
        p = y+a*z[:, None]
        ref = np.maximum.reduce([np.minimum(p[:, i], p[:, k])-p[:, j]
                                 for i in range(7) for j in range(i, 7) for k in range(j, 7)])
        verify(y, a[:, None], ref.min())


def test_controls():
    verify(np.array([3., 1., 1., 2., 0.]), np.ones((5, 1)), 1.)
    verify(np.array([0., 2., 2., 1.]), np.eye(4), 0.)
    for y, a in [([], [[]]), ([1., 2.], [[1.]]), ([0.], [[np.inf]]), ([2j], [[0.]])]:
        with pytest.raises(ValueError):
            bracket(y, a)


def test_limited_valley():
    y = np.array([1., 0., 1.])
    a = np.array([[0.], [2.], [0.]])
    h = np.array([[1.], [-1.]])
    b = np.array([.2, -.1])
    lo, hi, z, _ = bracket(y, a, limits=(h, b), start=[.15])
    np.testing.assert_allclose([lo, hi], .6, atol=1.e-10)
    assert np.all(h@z <= b+1.e-12)
    with pytest.raises(ValueError):
        bracket(y, a, limits=(h, b))
