"""Synthetic numerical references for area and absorption allocation."""
import numpy as np
import pytest
from scipy.optimize import linprog, minimize
from methods.absorption_budget.allocation import allocation


def test_equal_efficiencies():
    g, c = np.array([2., 4., -1.]), np.array([1., 2., .1])
    b = np.arange(12).reshape(3, 4) * .4
    a, p = allocation(g, c, b, opacity=True)
    np.testing.assert_allclose(a, -6*np.expm1(-b/3))
    np.testing.assert_allclose(p, 2*np.exp(-b/3))
    # The price rounds to 2, but the absorbed signal is still resolvable.
    tiny, _ = allocation(g, c, 1e-20, opacity=True)
    np.testing.assert_allclose(tiny, 2e-20, atol=0, rtol=1e-14)
    y, q = allocation(g, c, b)
    np.testing.assert_allclose(y, np.minimum(2*b, 6.))
    np.testing.assert_allclose(q, np.where(b < 3., 2., 0.))


def test_against_optimizers():
    rng = np.random.default_rng(734)
    grid = np.array([0., .01, .3, 2., 12.])
    for _ in range(8):
        c = rng.uniform(.4, 2., 7)
        g = rng.normal(1., 2., 7)
        for opt in (False, True):
            y, p = allocation(g, c, grid, opacity=opt)
            for b, value, price in zip(grid, y, p):
                # Each supporting line must dominate the entire value curve.
                assert max(y - (value + price*(grid - b))) < 1e-10
                if opt:
                    z = minimize(lambda x: g@np.expm1(-x), np.zeros(7),
                                 jac=lambda x: -g*np.exp(-x), method="SLSQP",
                                 constraints={"type": "ineq", "fun": lambda x: b - c@x,
                                              "jac": lambda x: -c},
                                 bounds=[(0., None)]*7, options={"ftol": 1e-12})
                else:
                    z = linprog(-g, c[None, :], [b], bounds=(0., 1.))
                assert z.success, z.message
                assert abs(value + z.fun) < 1e-8


def test_inactive_and_broadcast():
    b = np.array([0., 1., 2.])
    y, p = allocation([0., -2.], 1., b, opacity=True)
    np.testing.assert_array_equal(y, np.zeros_like(b))
    np.testing.assert_array_equal(p, np.zeros_like(b))
    y, p = allocation([1., 2.], [[1.], [2.]], 1.5)
    np.testing.assert_allclose([y, p], [2.5, 1.])


def test_invalid():
    for bad in [(1, 0, 1), (1, -1, 1), (1, 1, -1),
                (np.inf, 1, 1), (1, 1, np.nan), (1j, 1, 1)]:
        with pytest.raises(ValueError):
            allocation(*bad)
