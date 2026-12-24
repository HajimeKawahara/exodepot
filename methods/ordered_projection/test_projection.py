import numpy as np
import pytest
from scipy.optimize import LinearConstraint, minimize

from projection import ordered_projection


def reference(x, m, peak):
    n = len(x) // 2
    a = np.arange(-n, n + 1)
    d = np.abs(a[:, None] - [-m, m])
    i, j = np.where(np.all(d[:, None] <= d[None, :], -1) & ~np.eye(len(x), dtype=bool))
    I = np.eye(len(x))
    rules = [LinearConstraint(I[i] - I[j], 0, np.inf)] if len(i) else []
    fit = minimize(lambda u: 0.5 * ((u - x) ** 2).sum(), np.zeros_like(x),
                   jac=lambda u: u - x, constraints=rules, method="SLSQP",
                   bounds=[(0, peak)] * len(x), options={"ftol": 1e-12})
    assert fit.success
    return fit.x, i, j


def test_quadratic_program_and_error_estimate():
    rng = np.random.default_rng(3037)
    for n in (1, 3, 8):
        for m in range(1, n + 2):
            for x in rng.normal(0.3, 1.5, (4, 2 * n + 1)):
                solution, i, j = reference(x, m, 1.7)
                for sweeps in (1, 300):
                    profile, error = ordered_projection(x, m, 1.7, sweeps)
                    assert np.all(profile[i] >= profile[j])
                    assert np.linalg.norm(profile - solution) <= error + 1e-8
                np.testing.assert_allclose(profile, solution, atol=1e-8, rtol=0)


def test_center_and_unrestricted():
    y = [2, 0, -1, 3, 0]
    p, error = ordered_projection(y, 0, 4)
    np.testing.assert_allclose(p, 0.8)
    assert error < 1e-7
    np.testing.assert_allclose(ordered_projection(y, 10)[0], [1, 0, 0, 1, 0])
    np.testing.assert_allclose(ordered_projection([3], 0, 2)[0], [2])
    np.testing.assert_array_equal(ordered_projection([0], 0)[0], [0])
    np.testing.assert_allclose(ordered_projection([0, 1, 1, 2, 0], 0, 4)[0], [0, 4/3, 4/3, 4/3, 0])


def test_fixed_point_and_rescaling():
    y = np.array([0, 1, 3, 0.5, 2, 0, 0])
    z, error = ordered_projection(y, 1, 3)
    assert error < 1e-7
    np.testing.assert_allclose(ordered_projection(z, 1, 3)[0], z)
    np.testing.assert_allclose(ordered_projection(y * 1e-9, 1, 3e-9)[0], z * 1e-9)


def test_invalid_inputs():
    for args in [([], 0), ([1, 2], 1), ([1j], 0), ([[1]], 1), ([np.nan], 0),
                 ([1], 0.5), ([1], -1), ([1], 0, 0), ([1], 0, 2, True)]:
        with pytest.raises(ValueError):
            ordered_projection(*args)
