"""Enumerate every subset of a tiny population, including no selection."""
from itertools import product

import numpy as np
import pytest

from poisson_totals import estimate, inclusion


@pytest.mark.parametrize("budget", [0.6, 2.5, 4])
def test_exact_design_moments(budget):
    mass = np.array([[2, 1], [4, 2], [1, 0.5], [0.1, 5]])
    p = inclusion([8, 9, 300, 0], budget, 0.2)
    np.testing.assert_allclose(p.sum(), budget)
    assert (0 < p.min() <= p.max() <= 1)
    mean, direct, reported = np.zeros(2), np.zeros((2, 2)), np.zeros((2, 2))
    for subset in product([False, True], repeat=len(p)):
        chosen = np.array(subset)
        chance = np.where(chosen, p, 1-p).prod()
        total = np.zeros(2)
        if chosen.any():
            m, cov = estimate(np.log(mass[chosen]), p[chosen])
            total = np.exp(m).sum(axis=0)
            reported += chance * cov * np.outer(total, total)
        mean += chance * total
        error = total - mass.sum(axis=0)
        direct += chance * np.outer(error, error)
    np.testing.assert_allclose(mean, mass.sum(axis=0), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(reported, direct, atol=1e-13, rtol=1e-13)


def test_extremes():
    np.testing.assert_allclose(inclusion([1e308, 1e308, 0], 2.4), [1., 1., .4])
    np.testing.assert_allclose(inclusion([1., 2., 0.], 1.5, 1.), .5)
    p = inclusion([0., 2., 3., 1.], 4.)
    logs = np.array([[0., -1300], [1., -1500], [-np.inf, -900], [4., -np.inf]])
    m, cov = estimate(logs, p)
    np.testing.assert_array_equal(m, logs)
    np.testing.assert_array_equal(cov, 0.)


def test_input():
    for score, goal, floor in [([], 1, .2), ([-1, 1], 1, .2), ([0], 1, .1),
                               ([1], 2, 1), ([1], 0, .5), ([1], 1, 0)]:
        with pytest.raises(ValueError):
            inclusion(score, goal, floor)
    for m, p in [([[0]], [0]), ([[0]], [2]), ([1], [1]), ([[-np.inf]], [1]),
                 ([[0, 0], [0, 1]], [.3]), (np.empty((0, 1)), [])]:
        with pytest.raises(ValueError):
            estimate(m, p)
