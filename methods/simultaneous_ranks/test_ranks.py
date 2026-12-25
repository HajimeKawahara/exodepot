"""Synthetic reference values, tied statistics and complete-null size."""
from itertools import product

import numpy as np
import pytest

from methods.simultaneous_ranks.ranks import simultaneous


def test_mixed():
    x = np.array([[4, 1, 8], [2, 4, 5], [2, 0, 8], [0, 3, 9], [1, 9, 3]])
    result = simultaneous(x, ["upper", "lower", "two"])
    # The row minima, including both ends of the third column, are 1,3,1,2,2.
    np.testing.assert_array_equal(result.marginal, [0.2, 0.4, 1.0])
    np.testing.assert_array_equal(result.adjusted, [0.4, 0.8, 1.0])
    assert result.global_p == 0.4


def test_perfect_dependence_and_ties():
    x = np.array([[4], [4], [0], [2]], dtype=np.uint64)
    for repeat in (1, 12):
        r = simultaneous(np.repeat(x, repeat, axis=1))
        assert r.global_p == 0.5
        np.testing.assert_array_equal(r.adjusted, r.marginal)
    assert simultaneous(np.ones((8, 7)), "two").global_p == 1


def test_exchangeable_rows():
    for flat in product([0, 1], repeat=6):
        x = np.array(flat).reshape(3, 2)
        for sides in (["lower", "upper"], ["upper", "two"]):
            results = [simultaneous(np.roll(x, i, axis=0), sides) for i in range(3)]
            p = [r.global_p for r in results]
            for k in range(4):
                assert sum(q <= k / 3 for q in p) <= k
            assert all((r.adjusted >= r.marginal).all() for r in results)


@pytest.mark.parametrize("bad", [[], [[1]], [[], []], [[0], [np.nan]], [[0j], [1j]]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        simultaneous(bad)


def test_bad_sides():
    with pytest.raises(ValueError):
        simultaneous([[1], [2]], "either")
