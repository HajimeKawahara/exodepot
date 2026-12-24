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
    for bound in ordered_absorption([2, -1, 2], 0, budgets, cost=[1, 4, 3]):
        np.testing.assert_allclose(bound, -3*np.expm1(-budgets/8), rtol=1e-13, atol=0)


def test_cost_units_and_free_limit():
    w, c = [3., -1., 2.], np.array([2., .5, 3.])
    b = np.array([.01, 1., 6.])
    np.testing.assert_allclose(ordered_absorption(w, 0, b, cost=c),
                               ordered_absorption(w, 0, 7*b, cost=7*c))
    np.testing.assert_allclose(ordered_absorption(w, 0, 1., cost=1.),
                               ordered_absorption(w, 0, 1e308, cost=1e308))
    for bound in ordered_absorption(w, 1, b, cost=c):
        np.testing.assert_allclose(bound, allocation(w, c, b, opacity=True)[0])


def test_limits():
    w = [2., -1., 0., 1., 4.]
    np.testing.assert_allclose(ordered_absorption(w, 2, 1e-20), 4e-20, atol=0)
    for bound in ordered_absorption(w, 2, 2.):
        np.testing.assert_allclose(bound, allocation(w, 1., 2., opacity=True)[0])
    np.testing.assert_allclose(ordered_absorption(w, 1, 300.), ordered_profile(w, 1)[0])
    np.testing.assert_array_equal(ordered_absorption([-1.], 0, 2.), [0., 0.])


def direct(w, order, budget, c):
    # Solve directly in absorbed fractions with the nonlinear depth constraint.
    cost = dict(type="ineq", fun=lambda z: budget + c @ np.log1p(-z),
                jac=lambda z: -c / (1-z))
    direction = w / np.linalg.norm(w)
    fit = minimize(lambda z: -direction @ z, np.zeros_like(w), jac=lambda z: -direction,
                   constraints=[order, cost], method="SLSQP",
                   bounds=[(0., -np.expm1(-budget / x)) for x in c], options={"ftol": 1e-12})
    assert fit.success, fit.message
    return w @ fit.x


@pytest.mark.parametrize("weighted", [False, True])
def test_direct_optimization(weighted):
    rng = np.random.default_rng(792)
    costs = np.random.default_rng(901)
    budgets = [.05, 1.5, 4.]
    for n in (2, 4):
        grid = np.arange(-n, n+1)
        eye = np.eye(len(grid))
        for m in range(1, n):
            d = abs(grid[:, None] - [-m, m])
            i, j = np.where(np.all(d[:, None] <= d[None, :], -1) & (eye == 0))
            order = LinearConstraint(eye[i] - eye[j], 0., np.inf)
            for w in rng.normal(.2, 1., (4, len(grid))):
                c = costs.uniform(.5, 2., len(w)) if weighted else np.ones_like(w)
                ref = np.array([direct(w, order, b, c) for b in budgets])
                lo, hi = ordered_absorption(w, m, budgets, cost=c, sweeps=1)
                assert np.all(lo - 1e-8 <= ref) and np.all(ref <= hi + 1e-8)
                for bound in ordered_absorption(w, m, budgets, cost=c, sweeps=200):
                    np.testing.assert_allclose(bound, ref, atol=1e-8, rtol=0)


def test_invalid():
    for args in [([], 0, 1), ([1, 1], 0, 1), ([1j], 0, 1), ([1], -1, 1),
                 ([np.nan], 0, 1), ([1], 0, -1), ([1], 0, np.inf)]:
        with pytest.raises(ValueError):
            ordered_absorption(*args)
    for c in (0., -1., 1j, [1., 0., 2.], np.inf, np.nan, [1., 2.]):
        with pytest.raises(ValueError):
            ordered_absorption([2., -1., 2.], 0, 1., cost=c)
