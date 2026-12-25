"""Independent reference values for the visit menu."""
from itertools import product

import numpy as np
import pytest

from methods.repeat_design.allocation import choose

PAIR = [([[2., 0.]], [[0.]]), ([[0., 2.]], [[0.]])]
MENU = np.array(list(product(range(9), repeat=2)))


def test_need_both_bands():
    # Distance to the line segment with axis intercepts 2 sqrt(n_i).
    # For at most five visits the largest distance is 2 sqrt(6/5).
    c = choose(PAIR, MENU, MENU.sum(1), 2.25)
    assert c.status == "optimal" and c.lower_cost == 6
    n, m = MENU[c.index]
    assert n + m == 6 and min(n, m) >= 2
    np.testing.assert_allclose(c.gap, 2. * np.sqrt(n*m/(n+m)))
    np.testing.assert_allclose(np.linalg.norm(np.concatenate(c.weights)), 1.)
    actual = min(2 * np.sqrt(h) * w.item() for h, w in zip((n, m), c.weights))
    np.testing.assert_allclose(c.gap, actual)
    assert c.evaluations < len(MENU) // 2


def test_segment_to_point():
    rng = np.random.default_rng(789)
    for _ in range(20):
        a, b = rng.normal(size=(4, 2)), rng.normal(size=(4, 1))
        blocks = [(a[:3], b[:3]), (a[3:], b[3:])]
        # Shared noise leaves a floor in each visit mean.
        counts = MENU / (1. + .2 * (MENU - 1.))
        cost = MENU @ np.array([2., 3.])
        gaps = []
        for n, m in counts:
            raw = (a - b) * np.sqrt([[n], [n], [n], [m]])
            x, y = raw.T
            delta = y - x
            h = np.clip(-x @ delta / (delta @ delta), 0., 1.) if n + m else 0.
            gaps.append(np.linalg.norm(x + h * delta))
        goal = .83 * max(gaps)
        result = choose(blocks, counts, cost, goal)
        assert result.status == "optimal"
        assert result.lower_cost == cost[result.index] == cost[gaps >= goal].min()
        np.testing.assert_allclose(result.gap, gaps[result.index], atol=1.e-7)


def test_uncertain_and_empty_menu():
    cost = MENU.sum(1)
    assert choose(PAIR, MENU, cost, 5.).status == "infeasible"
    assert choose(PAIR, MENU, cost, 2.25, steps=1).status == "unresolved"
    assert choose(PAIR, [[1., 1.]], [2.], np.sqrt(2.) + 1.e-9).status == "unresolved"
    c = choose(PAIR, [[1., 1.], [2., 2.]], [2., 4.], np.sqrt(2.) + 1.e-9)
    assert c.status == "feasible" and c.lower_cost == 2. and c.index == 1


@pytest.mark.parametrize("counts,cost", [([], []), ([[0., -1.]], [2.]), ([[1.]], [1.]),
                                         ([[1., 2.]], []), ([[np.nan, 1.]], [0.])])
def test_bad_inputs(counts, cost):
    with pytest.raises(ValueError):
        choose(PAIR, counts, cost, 2.)
