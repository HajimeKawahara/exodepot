import numpy as np
import pytest
from numpy.testing import assert_allclose

from ceiling import yield_ceiling


def test_competing_events_and_splits():
    # A counted event costs 3. A loss step takes 1. A split makes
    # two descendants with exactly the remaining energy between them.
    x = np.arange(41)
    rate = np.where(x >= 3, 1 + np.cos(x) ** 2, 0)
    loss = 2 + x / 4
    bound = x * yield_ceiling(x, rate, loss, 3)
    for branching in (0.0, 0.7):
        mean = np.zeros(len(x))
        for i in range(3, len(x)):
            event = rate[i] / (loss[i] + rate[i])
            follow = event * (1 + mean[i - 3]) + (1 - event) * mean[i - 1]
            j = i // 2
            mean[i] = (1 - branching) * follow + branching * (mean[j] + mean[i - j])
        assert np.all(mean <= bound + 1e-13)
        assert mean[-1] > 0


def test_constant_rate_and_extreme_ratios():
    x = [1, 2, 3, 4]
    r = np.array([[2.0], [0.0], [1e280]]) * np.ones(4)
    d = np.ones(4)
    y = yield_ceiling(x, r, d, [1, 2, 3])
    assert_allclose(y, [[2 / 3] * 4, [0] * 4, [0, 0, 1 / 3, 1 / 3]])

    assert np.all(yield_ceiling(x, [0.1] * 4, [1e308] * 4, 1) > 0)


def test_interval_interior_and_knots():
    x = np.array([1, 3, 4, 8])
    r = np.array([0, 5, 4, 8])
    d = np.array([1, 2, 2, 3])
    y = yield_ceiling(x, r, d, 1)
    z = np.linspace(1, 8, 501)
    a = np.interp(z, x, r)
    b = np.interp(z, x, d)
    assert np.all(a / (a + b) <= y[np.searchsorted(x, z)] + 1e-14)
    assert_allclose(y, [0, 5 / 6, 5 / 6, 5 / 6])


def test_invalid():
    for x, r, d, gap in [
        ([2, 3], [1, 1], [1, 1], 1),
        ([1, 1], [1, 1], [1, 1], 1),
        ([0, 2], [1, 1], [1, 1], 0),
        ([0, 2], [1, 1], [2, 1], 1),
        ([0, 2], [1, 1], [0, 1], 1),
        ([0, 2], [-1, 1], [1, 1], 1),
        ([0, 2], [1, 1], [1, np.nan], 1),
        ([0, 2], [1], [1, 1], 1),
    ]:
        with pytest.raises(ValueError):
            yield_ceiling(x, r, d, gap)
