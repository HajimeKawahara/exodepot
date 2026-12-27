import numpy as np
import pytest
from scipy.optimize import linprog

from bound import max_export


def test_two_reservoirs_and_one_mixed_face():
    assert max_export([3, 5], [7, 2], [7, 2]) == 15
    assert max_export(6, 10, 14) == 12
    assert max_export([0, 0], -1, 1) == 0
    assert max_export([0, 2], [-10, 3], [90, 3]) == 0


def test_against_linear_program():
    rng = np.random.default_rng(806)
    for n in (1, 2, 5, 16):
        for _ in range(8):
            c = rng.uniform(0, 4, n)
            lo = rng.normal(size=n)
            hi = lo + rng.random(n)
            both = np.column_stack((np.eye(n), np.eye(n)))
            result = linprog(np.r_[-hi, lo], both, c, [np.r_[np.ones(n), -np.ones(n)]], [0])
            assert result.success
            value = max_export(c, lo, hi)
            np.testing.assert_allclose(value, -result.fun, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(max_export(c, lo - 8, hi - 8), value, atol=1e-12)


def test_invalid():
    for bad in [(-1, 0, 1), (1, 2, 0), (1, 0, np.inf), (1, np.nan, 5), (1j, 0, 1)]:
        with pytest.raises(ValueError):
            max_export(*bad)
