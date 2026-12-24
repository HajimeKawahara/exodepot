import numpy as np
import pytest
from scipy.optimize import linprog

from methods.ordered_exchange.prices import exchange_bound


def test_ordered_support():
    rng = np.random.default_rng(121)
    for r in (0, 1, 2, 7):
        for s in (-1, 0, 1):
            x = np.arange(-5, 6) * (s or 1)
            i, j = np.where((x[:, None] < x) & (x[:, None] + x >= 2*r))
            a = np.eye(len(x))[j] - np.eye(len(x))[i]
            if not s:
                a = np.vstack((a, a[:, ::-1]))
            w = rng.normal(size=(5, len(x)))
            value, fast, loss = exchange_bound(w, -w, r, 3.4, side=s)
            assert np.all(fast >= 0) and np.all(loss >= 0)
            for v, row in zip(value, w):
                z = linprog(-row, A_ub=np.vstack((a, np.ones_like(x))),
                            b_ub=np.r_[np.zeros(len(a)), 3.4], bounds=(0., 1.))
                assert z.success
                np.testing.assert_allclose(v, -z.fun, atol=1e-11, rtol=0.)


def test_defect_bound():
    # Maximize the objective minus its two prices over independent q, a, l.
    rng = np.random.default_rng(1259)
    for s in [-1, 0, 1]:
        x = np.arange(-4, 5) * (s or 1)
        n = len(x)
        i, j = np.where((x[:, None] < x) & (x[:, None] + x >= 2))
        c = np.eye(n)[j] - np.eye(n)[i]
        if not s:
            c = np.vstack((c, c[:, ::-1]))
        allowed = (x if s else abs(x)) > 1
        mat = np.vstack((np.pad(c, ((0, 0), (0, 2*n))), np.repeat([1, 1, -1], n)))
        for _ in range(20):
            w, v, u = rng.normal(size=(3, n))
            value, f, h = exchange_bound(w, u, 1, 2.7, side=s, extra_gain=v)
            assert np.all(f[~allowed] == 0.)
            b = [(0., 1.)]*n + [(0., float(a)) for a in allowed] + [(0., 2.)]*n
            result = linprog(-np.r_[w, v-f, u-h], A_ub=mat, b_ub=np.r_[np.zeros(len(c)), 2.7], bounds=b)
            assert result.success and -result.fun <= value + 1e-10


def test_unrestricted_sum():
    val, fast, loss = exchange_bound([-2, 1, 3], -1, 0)
    np.testing.assert_allclose(val, 2.)
    np.testing.assert_array_equal(fast, [0, 0, 3])
    np.testing.assert_array_equal(loss, [0, 0, 0])


def test_invalid():
    for k in (dict(radius=-1), dict(radius=.5), dict(radius=1, side=-2), dict(radius=1, budget=-1)):
        with pytest.raises(ValueError):
            exchange_bound([1], [0], **k)
    for a in ([], [1, 2], [1j], [np.inf]):
        with pytest.raises(ValueError):
            exchange_bound(a, 0, 1)
