import numpy as np
import pytest

from methods.mixture_load.load import minimum_load


def test_peak_and_mean():
    responses = [[4, -1], [1, 0]]
    for mean, expected in [(False, 0.6), (True, 0.375)]:
        load, bound, weights = minimum_load(responses, [1, 1], [1, 0], 3, mean=mean)
        np.testing.assert_allclose([load, bound], expected, atol=1e-12)
        assert (weights * responses).sum() >= 3 - 1e-12


def test_flux_and_unused_area():
    load, bound, w = minimum_load([[4, -3]], [2, 0], [3, 0], 2)
    np.testing.assert_allclose([load, bound], 1.5)
    np.testing.assert_allclose(w, [[.5, 0.]])
    with pytest.raises(ValueError, match="infeasible"):
        minimum_load([[4]], [2], [3], 2.1)


def test_against_polygon_vertices():
    # With two components the single-row feasible set is a polygon.
    # Intersect each pair of edges and evaluate the objective explicitly.
    rng = np.random.default_rng(439)
    for _ in range(40):
        f, h = rng.uniform(0, 3, size=(2, 2))
        v = np.array([rng.uniform(.5, 3), rng.normal()])
        a = np.vstack((-np.eye(2), np.ones(2), f, -v))
        t = .7 * v[0] / max(1., f[0])
        b = np.array([0., 0., 1., 1., -t])
        vertices = []
        for i in range(len(b)):
            for j in range(i):
                x = np.linalg.solve(a[[i, j]], b[[i, j]])
                if (a @ x - b).max() < 1e-10:
                    vertices.append(x @ h)
        for mean in (False, True):
            value, lower, w = minimum_load([v], f, h, t, mean=mean)
            assert (a @ w[0] - b).max() < 1e-10
            np.testing.assert_allclose([value, lower], min(vertices), rtol=0., atol=1e-10)


def test_trivial_and_invalid():
    assert minimum_load([[1]], [1], [0], .3)[0] == 0
    assert minimum_load([[-1]], [0], [1], 0)[0] == 0
    for args in [([], [], [], 1), ([[1]], [0], [-1], 1), ([[1]], [1], [1], np.nan),
                 ([[1j]], [0], [1], 1), ([[1]], [1, 1], [1], 1)]:
        with pytest.raises(ValueError):
            minimum_load(*args)
