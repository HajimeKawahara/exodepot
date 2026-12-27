from itertools import product

import numpy as np
import pytest

from methods.posterior_bounds.weights import probability_bounds


def test_vertices():
    rng = np.random.default_rng(301)
    for n in range(1, 8):
        signs = np.array(list(product((-1, 1), repeat=n)))
        for _ in range(12):
            p = rng.random(n)
            w = rng.normal(size=n)
            e = rng.uniform(0, 2, n)
            vertices = np.exp(w + signs * e)
            means = vertices @ p / vertices.sum(axis=1)
            actual = probability_bounds(p, w, e)
            np.testing.assert_allclose(actual, [means.min(), means.max()],
                                       rtol=0, atol=1e-12)


def test_limits():
    for offset in [0, 2000, -2000]:
        bounds = probability_bounds([.8, 0, .2], [offset, -np.inf, offset], np.log(2))
        np.testing.assert_allclose(bounds, [.32, .68], rtol=0, atol=1e-14)
    assert probability_bounds([.4, .4], [5, 1], 30) == (.4, .4)
    assert probability_bounds([0, 1], [0, -1000], 500) == (0, .5)
    assert probability_bounds([1, 0], [0, -1000], 500) == (.5, 1)
    lo, hi = probability_bounds([.3, .3, .6], [0, 0, -1000], 500)
    np.testing.assert_allclose([lo, hi], [.3, .4])
    np.testing.assert_allclose(probability_bounds([0, 1], np.log([3, 1]), 0), .25)


def test_invalid():
    for p, w, e in [
        ([], [], 0), ([[1]], [[0]], 0), ([1], [0, 0], 1), ([1], [0], [1, 2]),
        ([1.1], [0], 1), ([np.nan], [0], 1), ([0], [-np.inf], 0),
        ([0], [np.inf], 0), ([0], [np.nan], 0), ([1], [0], -1),
        ([1], [0], np.inf), ([1], [0], np.nan), ([1, 0], [1e308, -1e308], 0)
    ]:
        with pytest.raises(ValueError):
            probability_bounds(p, w, e)
