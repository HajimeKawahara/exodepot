import numpy as np
import pytest
from scipy.optimize import linprog

from budget import budget_profile
from methods.ordered_profiles.order import ordered_profile


def test_linear_programs_and_dual_prices():
    rng = np.random.default_rng(635)
    for n in (0, 1, 4, 9):
        v = np.arange(-n, n + 1)
        eye = np.eye(len(v))
        for m in range(n + 2):
            d = np.abs(v[:, None] - [-m, m])
            i, j = np.where(np.all(d[:, None] <= d[None, :], -1))
            a = np.vstack([eye[j] - eye[i], np.ones(len(v))])
            for cap in (0.0, 0.6, 2.0, n + 0.25, 5*n + 1):
                w = rng.normal(size=(3, len(v)))
                value, x, p = budget_profile(w, m, cap)
                assert np.all(x[:, i] >= x[:, j])
                assert np.all(x.sum(1) < cap + 1e-11)
                assert np.all((x >= 0) & (x <= 1))
                assert np.all(p >= 0)
                dual = ordered_profile(w - p[:, None], m)[0] + cap * p
                np.testing.assert_allclose(value, dual, atol=1e-11, rtol=0)
                for row, y, h in zip(w, x, value):
                    sol = linprog(-row, a, np.r_[np.zeros(len(i)), cap], bounds=(0, 1))
                    assert sol.success
                    np.testing.assert_allclose([row @ y, h], -sol.fun, atol=1e-11, rtol=0)


def test_fractional_opposite_wings():
    h, f, p = budget_profile([2., -1., 2.], 0, 1.5)
    np.testing.assert_allclose(f, 0.5)
    np.testing.assert_allclose([h, p], [1.5, 1.0])


def test_ties_and_leading_axes():
    w = np.arange(105).reshape(3, 5, 7) % 4
    h, f, p = budget_profile(w, 1, 3.2)
    np.testing.assert_allclose((w*f).sum(-1), h)
    assert h.shape == p.shape == (3, 5)
    assert np.max(f.sum(-1)) <= 3.2 + 1e-12
    np.testing.assert_array_equal(budget_profile(-w, 2, 3.2)[0], 0)


def test_validation():
    for cap in ([-1], np.inf, -0.5, 3j, np.nan):
        with pytest.raises(ValueError):
            budget_profile([1, 2, 1], 1, cap)
    with pytest.raises(ValueError):
        budget_profile([1, 1], 0, 1)
