import numpy as np
import pytest

from methods.collision_coverage.pairs import coverage


def test_zero_estimate_and_absence():
    # The table explicitly gives zero for (0, 1). An estimate fills (1, 2).
    matrix = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    want = np.triu(np.ones((3, 3), bool), 1)
    result = coverage(want, [[0, 1], [0, 2]], [[100, 500], [200, 400]], 500)
    assert matrix[result.covered].tolist() == [0.0]
    assert matrix[result.outside].tolist() == [2.0]
    assert matrix[result.missing].tolist() == [1.0]
    empty = coverage(want, [], [], 500)
    np.testing.assert_array_equal(empty.missing, want)


def test_against_direct_lookup():
    want = np.triu(np.ones((5, 5), bool), 1)
    want[1, 4] = False
    table = {(1, 4): (1, 5), (0, 2): (3, 3), (3, 4): (2, 4), (1, 2): (3, 5)}
    t = np.array([[1, 2, 3], [4, 5, 6]])
    result = coverage(want, list(table), list(table.values()), t)
    for index in np.ndindex(t.shape):
        for pair in np.ndindex(want.shape):
            listed = pair in table
            valid = listed and table[pair][0] <= t[index] <= table[pair][1]
            expected = np.array([valid, listed and not valid, not listed]) & want[pair]
            np.testing.assert_array_equal([x[index + pair] for x in result], expected)


@pytest.mark.parametrize(
    "pairs", [[[0, 0]], [[1, 0]], [[0, 2]], [[0, 1]] * 2, [[0.0, 1.0]]]
)
def test_invalid_pairs(pairs):
    with pytest.raises(ValueError):
        coverage(np.zeros((2, 2), bool), pairs, [[1, 2]] * len(pairs), 1)


def test_invalid_requests_and_ranges():
    want = np.array([[False, True], [False, False]])
    for mask in [want.T, want.astype(int), want[:1]]:
        with pytest.raises(ValueError):
            coverage(mask, [[0, 1]], [[1, 2]], 1)
    for bounds, t in [([], 1), ([[2, 1]], 1), ([[1, np.inf]], 1), ([[1, 2]], 0)]:
        with pytest.raises(ValueError):
            coverage(want, [[0, 1]], bounds, t)
