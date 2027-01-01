import numpy as np
import pytest

from ring_coverage import coverage


def test_wrap_and_contact():
    x = np.arange(4)*np.pi/2
    a = np.array([[-1, 0, 1, 0], [0, 1, 1, 1], [1, 1, 1, 1], [-1, -1, -1, -1]])
    z = np.zeros_like(a)
    f, g, h = coverage([x]*3, [a, z, z])
    np.testing.assert_allclose(f, [.5, 1., 1., 0.])
    np.testing.assert_allclose(g, [.5, 0., 0., 1.])
    np.testing.assert_array_equal(h, [-1., 0., 1., -1.])
    np.testing.assert_allclose(coverage([x]*3, [a[0], z[0], z[0]], nearest=True), [.25, .75, -1.])


def test_two_crossings_in_one_cell():
    x = [0., np.pi]
    # Each half turn is accepted only between 1/4 and 3/4 of the cell.
    f, gap, h = coverage([x]*3, [[0, 0], [-2, 2], [2, -2]], margin=-1.)
    np.testing.assert_allclose([f, gap, h], [.5, .25, -2.])


@pytest.mark.parametrize("nearest", [True, False])
def test_irregular(nearest):
    rng = np.random.default_rng(31)
    x = [rng.uniform(-np.pi, np.pi, n) for n in (8, 5, 12)]
    y = [rng.normal(size=(3, len(p))) for p in x]
    f, gap, h = coverage(x, y, .2, nearest)
    n = 100000
    a = 2*np.pi*np.arange(n)/n
    for i in range(3):
        def sampled(p, z):
            if nearest:
                return z[i, np.cos(a[:, None]-p).argmax(1)]
            return np.interp(a, p, z[i], period=2*np.pi)
        c, s, b = [sampled(*r) for r in zip(x, y)]
        diff = c-np.maximum(s, b)
        idx = np.flatnonzero(diff > .2)
        longest = np.diff(np.r_[idx, idx[0]+n]).max()-1 if len(idx) else n
        assert abs(f[i]-len(idx)/n) < 8/n
        assert abs(gap[i]-longest/n) < 3/n
        assert h[i] <= diff.min()+1e-12


def test_reject():
    x, z = [0., 1.], [0., 0.]
    with pytest.raises(ValueError):
        coverage([x, x, [0., 2*np.pi]], [z]*3)
    with pytest.raises(ValueError):
        coverage([x]*3, [z, z, [z]])
