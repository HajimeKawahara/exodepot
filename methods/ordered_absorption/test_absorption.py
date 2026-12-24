import numpy as np
import pytest
from scipy.optimize import LinearConstraint, minimize

from methods.absorption_budget.allocation import allocation
from methods.ordered_absorption.absorption import ordered_absorption
from methods.ordered_profiles.order import ordered_profile


def test_forced_center():
    # Both wings force a negative-weight center. All three depths coincide.
    budgets = np.array([[1.5, 0.], [1e-20, 10.]])
    for bound in ordered_absorption([2, -1, 2], 0, budgets):
        np.testing.assert_allclose(bound, -3*np.expm1(-budgets/3), rtol=1e-13)


def test_limits():
    w = [2., -1., 0., 1., 4.]
    np.testing.assert_allclose(ordered_absorption(w, 2, 1e-20), 4e-20, atol=0)
    for bound in ordered_absorption(w, 2, 2.):
        np.testing.assert_allclose(bound, allocation(w, 1., 2., opacity=True)[0])
    np.testing.assert_allclose(ordered_absorption(w, 1, 300.), ordered_profile(w, 1)[0])
    np.testing.assert_array_equal(ordered_absorption([-1.], 0, 2.), [0., 0.])


def direct(w, order, budget):
    # Solve in absorbed fractions z. The depth cost is -sum(log(1-z)).
    cost = dict(type="ineq", fun=lambda z: budget + np.log1p(-z).sum(),
                jac=lambda z: -1 / (1-z))
    fit = minimize(lambda z: -w @ z, np.zeros_like(w), jac=lambda z: -w,
                   constraints=[order, cost], method="SLSQP",
                   bounds=[(0., -np.expm1(-budget))] * len(w), options={"ftol": 1e-12})
    assert fit.success, fit.message
    return -fit.fun


def test_direct_optimization():
    rng = np.random.default_rng(792)
    budgets = [.05, 1.5, 4.]
    for n in (2, 4):
        grid = np.arange(-n, n+1)
        eye = np.eye(len(grid))
        for m in range(1, n):
            d = abs(grid[:, None] - [-m, m])
            i, j = np.where(np.all(d[:, None] <= d[None, :], -1) & (eye == 0))
            order = LinearConstraint(eye[i] - eye[j], 0., np.inf)
            for w in rng.normal(.2, 1., (4, len(grid))):
                ref = np.array([direct(w, order, b) for b in budgets])
                lo, hi = ordered_absorption(w, m, budgets, sweeps=1)
                assert np.all(lo - 1e-8 <= ref) and np.all(ref <= hi + 1e-8)
                for bound in ordered_absorption(w, m, budgets, sweeps=200):
                    np.testing.assert_allclose(bound, ref, atol=1e-8, rtol=0)


def test_invalid():
    for args in [([], 0, 1), ([1, 1], 0, 1), ([1j], 0, 1), ([1], -1, 1),
                 ([np.nan], 0, 1), ([1], 0, -1), ([1], 0, np.inf)]:
        with pytest.raises(ValueError):
            ordered_absorption(*args)
