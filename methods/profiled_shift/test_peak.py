"""Synthetic references for common shifts and uncertain line amplitudes."""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from methods.profiled_shift.peak import profiled_shift


def test_off_grid_signal():
    x = np.array([-3., -2., -1., 1., 3.])
    # The template at v is [1, v] in each of two independent bands.
    y = np.array([1.6, 0.7])
    truth = .35
    p = y[:, None]*(1 + truth*x)
    n = np.tile(1 + x*x, (2, 1))
    v, a, g = profiled_shift(x, p, n)
    np.testing.assert_allclose(v, truth, atol=1e-10)
    np.testing.assert_allclose(a, y, atol=1e-10)
    np.testing.assert_allclose(g, (y@y)*(1 + truth**2), atol=1e-10)


def test_bounds_and_edges():
    x = [-1., 0., 1.]
    p = np.array([[-1., -2., -3.], [2., 3., 4.]])
    n = np.ones_like(p)
    v, a, g = profiled_shift(x, p, n, bounds=(0., 1.5))
    np.testing.assert_allclose([v, *a, g], [1., 0., 1.5, 9.75])
    v, a, g = profiled_shift(x, p, n, bounds=(1., 1.))
    np.testing.assert_allclose([*a, g], [1., 1., 0.])


def test_against_direct_pixel_fits():
    rng = np.random.default_rng(837)
    grid = np.arange(7)*.5
    fine = np.linspace(0., 3., 601)
    for count in (1, 2, 3):
        for _ in range(10):
            spectra = rng.normal(size=(4, count, 6))
            data = rng.normal(size=(count, 6))

            def pixels(v):
                i = min(int(v), 2)
                return spectra[i]*(i + 1 - v) + spectra[i+1]*(v - i)

            def cost(v):
                f = pixels(v)
                a = np.clip((data*f).sum(1)/(f*f).sum(1), 0., .8)
                return ((data - a[:, None]*f)**2).sum() - (data*data).sum()

            model = np.stack([pixels(v) for v in grid], axis=1)
            p = (model*data[:, None, :]).sum(2)
            n = (model*model).sum(2)
            v, a, g = profiled_shift(grid, p, n, (0., .8))
            z = np.array([cost(w) for w in fine])
            local = np.nonzero((z[1:-1] < z[:-2]) & (z[1:-1] <= z[2:]))[0]
            ref = [minimize_scalar(cost, bounds=(fine[k], fine[k+2]), method="bounded",
                                   options={"xatol": 1e-13}).fun for k in local]
            assert abs(cost(v) + g) < 1e-10
            assert abs(min([z.min(), *ref]) + g) < 1e-8


def test_invalid():
    a = [[1., 1., 1.]]
    for x, p, n, b in [
        ([1, 2], a, a, (0, 1)), ([1, 2, 4], a, a, (0, 1)),
        ([1, 2, 3], a, [[1, 0, 1]], (0, 1)),
        ([1, 2, 3], a, [[1, .01, .01]], (0, 1)),
        ([1, 2, 3], a, [[1, 1, np.nan]], (0, 1)),
        ([1, 2, 3], [a], a, (0, 1)), ([1, 2, 3], a, a, (2, 1)),
    ]:
        with pytest.raises(ValueError):
            profiled_shift(x, p, n, b)
