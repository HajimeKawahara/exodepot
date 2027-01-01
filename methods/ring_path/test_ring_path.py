from itertools import product

import numpy as np
import pytest

from ring_path import ring_path


def exhaustive(z):
    rows, cols = z.shape
    turns = product(range(rows), repeat=cols)
    return max(min(min(z[r, i], z[r, (i+1) % cols]) for i, r in enumerate(turn))
               for turn in turns if all(abs(turn[i]-turn[i-1]) <= 1 for i in range(cols)))


def test_around_seam():
    y = [[2, 2, 2, -1], [2, -2, 2, 2]]
    np.testing.assert_array_equal(ring_path(y), [-1, 2, 2])
    for z in (np.roll(y, 1, axis=1), np.flip(y, axis=1), np.flip(y, axis=0)):
        np.testing.assert_array_equal(ring_path(z), [-1, 2, 2])


def test_gaps():
    # A high pixel at every longitude need not make a connected feature.
    np.testing.assert_array_equal(ring_path([[1, 0, 1, 0], [0, 1, 0, 1]]), [0, 0, 1])
    np.testing.assert_array_equal(ring_path([[2, 2, 1], [0, 0, 0], [2, 1, 2]]), [1, 1, 2])


def test_reference():
    z = np.random.default_rng(3).normal(size=(4, 6, 3, 5))
    low, middle, high = ring_path(z)
    ref = [[exhaustive(v) for v in batch] for batch in z]
    np.testing.assert_array_equal(middle, ref)
    assert np.all((low <= middle) & (middle <= high))


def test_inputs():
    np.testing.assert_array_equal(ring_path([[-2, 2]]), [-2, -2, -2])
    for x in ([], [[1]], [[1, np.inf]], np.zeros((0, 10))):
        with pytest.raises(ValueError):
            ring_path(x)
