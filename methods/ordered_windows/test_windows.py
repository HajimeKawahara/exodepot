from itertools import product

import numpy as np
import pytest

from methods.ordered_windows.windows import Windows


@pytest.mark.parametrize("rank", [6, 11])
@pytest.mark.parametrize("slots", [
    [(0, 11, 2)],
    [(0, 7, 3), (1, 9, 1), (2, 11, 2)],
    [(0, 4, 2), (4, 8, 3), (8, 11, 3)],
])
def test_enumerate(slots, rank):
    rng = np.random.default_rng(232)
    a = rng.normal(size=(11, rank))
    c = a @ a.T
    y = rng.normal(size=(15, rank)) @ a.T
    values, starts = Windows(c, slots)(y)
    for x, v, j in zip(y, values, starts):
        ref = {}
        for loc in product(*(range(i, k - w + 1) for i, k, w in slots)):
            groups = [slice(q, q + w) for q, (_, _, w) in zip(loc, slots)]
            if any(l.stop > r.start for l, r in zip(groups, groups[1:])):
                continue
            ref[loc] = sum(x[g] @ np.linalg.solve(c[g, g], x[g]) for g in groups)
        np.testing.assert_allclose([v, ref[tuple(j)]], max(ref.values()), rtol=2e-12, atol=2e-12)


def test_example():
    result, starts = Windows(np.eye(4), [(0, 4, 2), (0, 4, 1)])([[0, 3, 4, 2]])
    np.testing.assert_allclose(result, [29])
    np.testing.assert_array_equal(starts, [[1, 3]])


def test_invalid():
    for spec in ([], [(0, 3, 0)], [(0, 3, 2), (0, 3, 2)], [(0, 3, 1.5)]):
        with pytest.raises(ValueError):
            Windows(np.eye(3), spec)
    with pytest.raises(ValueError):
        Windows([[1, 2], [2, 1]], [(0, 2, 1)])
    with pytest.raises(np.linalg.LinAlgError):
        Windows(np.ones((2, 2)), [(0, 2, 2)])
    with pytest.raises(ValueError):
        Windows(np.eye(3), [(0, 3, 2)])([[1, 2]])
