import numpy as np
import pytest

from methods.level_currents.currents import group_currents


def test_cycle_and_reverse():
    events = np.zeros((3, 3, 3))
    events[0, 0, 1] = events[1, 1, 2] = events[2, 2, 0] = 4
    groups = [[False, True, True], [False, False, True]]
    expected = np.array([[4, 0, -4], [0, 4, -4]])
    both = np.stack([events, events.swapaxes(-1, -2)])
    np.testing.assert_array_equal(group_currents(both, groups), [expected, -expected])


def test_huge_internal_transfer():
    events = np.zeros((1, 3, 3))
    events[0, 0, 1] = 1.e30
    events[0, 2, 0] = 7
    events[0, 0, 2] = 5
    groups = [[True, True, False], [False, False, True]]
    np.testing.assert_array_equal(group_currents(events, groups), [[2], [-2]])


def test_level_equations():
    rng = np.random.default_rng(26)
    f = rng.random((2, 5, 3, 8, 8))
    groups = rng.random((9, 8)) > 0.5
    reference = (f.sum(-2) - f.sum(-1)) @ groups.T
    np.testing.assert_allclose(group_currents(f, groups), reference.swapaxes(-1, -2),
                               atol=1.e-13)


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf])
def test_invalid(bad):
    with pytest.raises(ValueError):
        group_currents([[[bad]]], [[True]])
    with pytest.raises(ValueError):
        group_currents([[[0]]], [[1]])
