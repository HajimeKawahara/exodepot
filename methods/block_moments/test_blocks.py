from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose

from blocks import block_moments


def direct(x, lengths, width):
    total = 0.0
    for visit in np.split(x, np.cumsum(lengths)[:-1]):
        for offset in range(width):
            ids = (np.arange(len(visit)) + offset) // width
            total += np.sum(np.bincount(ids, weights=visit) ** 2)
    return total / width


def test_all_offsets_and_joint_fourth_moment():
    # Three-point quadrature exactly integrates the fourth moments in this test.
    # A singular residual covariance also correlates the two visits.
    root = np.array([[1, 2], [2, -1], [-1, 0], [1, 1], [-3, -2]], float)
    lengths, widths = [3, 2], [1, 2, 5]
    rows, weights = [], []
    for p in product([-1, 0, 1], repeat=2):
        x = np.sqrt(3) * root @ p
        y, mean, cov = block_moments(x, root @ root.T, lengths, widths)
        assert_allclose(y, [direct(x, lengths, w) for w in widths], atol=1e-13)
        rows.append(y)
        weights.append(np.prod([1 / 6 if i else 2 / 3 for i in p]))
    assert_allclose(np.array(weights) @ rows, mean)
    d = np.array(rows) - mean
    assert_allclose((d.T * weights) @ d, cov)


def test_independent_singletons():
    y, mean, cov = block_moments([1, 2], np.eye(2), [1, 1], [1, 4])
    assert_allclose(y, 5)
    assert_allclose(mean, 2)
    assert_allclose(cov, 4)


def test_invalid_inputs():
    for a, c, lengths, widths in [
        ([], [], [], [1]),
        ([0, 0], np.eye(2), [1], [1]),
        ([0, 0], np.eye(2), [2], [0]),
        ([0, 0], np.eye(2), [2], [1.5]),
        ([np.nan, 0], np.eye(2), [2], [1]),
        ([1, 2], [[1, 2], [2, 1]], [2], [1]),
        ([1, 2], [[2, 1], [0, 1]], [2], [1]),
    ]:
        with pytest.raises(ValueError):
            block_moments(a, c, lengths, widths)
