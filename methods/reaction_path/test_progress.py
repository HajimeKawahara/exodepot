import numpy as np
import pytest

from methods.reaction_path.progress import advance

# A2, B2, AB, A, B
FORMULA = [[2, 0, 1, 1, 0], [0, 2, 1, 0, 1]]
CHANGES = [[-1, -1, 2, 0, 0], [0, 0, -1, 1, 1]]


def test_shared_reactant():
    x = np.array([3, 2, 0, 0, 0])
    r = advance(x, CHANGES, [.75, .5], FORMULA)
    np.testing.assert_allclose(r.extents, [1.5, 1.5])
    np.testing.assert_allclose(r.amounts, [1.5, .5, 1.5, 1.5, 1.5])
    np.testing.assert_allclose(r.mole_fractions, r.amounts / 6.5)
    np.testing.assert_array_equal(x, [3, 2, 0, 0, 0])
    reverse = advance(x, CHANGES[::-1], [.5, .75], FORMULA)
    np.testing.assert_allclose(reverse.extents, [0., 1.5])


def test_limits():
    r = advance([3, 2, 0, 0, 0], CHANGES, [[0, 0], [1, 1]], FORMULA)
    np.testing.assert_array_equal(r.amounts, [[3, 2, 0, 0, 0], [1, 0, 0, 4, 4]])
    y = advance([1, 0], [[-3, 1]], [1], [[1, 3]])
    np.testing.assert_allclose(y.mole_fractions, [0, 1])


def test_broadcast_and_conservation():
    rng = np.random.default_rng(3317)
    x = rng.random((200, 1, 5))
    f = rng.random((6, 2))
    r = advance(x, CHANGES, f, FORMULA)
    u = f[:, 0] * np.minimum(x[..., 0], x[..., 1])
    v = f[:, 1] * (x[..., 2] + 2 * u)
    np.testing.assert_allclose(r.extents, np.stack([u, v], axis=-1))
    np.testing.assert_allclose((r.amounts - x) @ np.transpose(FORMULA), 0., atol=2e-15)
    np.testing.assert_allclose(r.mole_fractions.sum(-1), 1.)
    assert r.amounts.min() >= 0.


@pytest.mark.parametrize("x, changes, f", [
    ([0]*5, CHANGES, [0, 1]), ([1]*5, CHANGES, [-.1, .2]),
    ([1]*5, CHANGES, [np.nan, .2]), ([1]*5, CHANGES, [0, 1.1]),
    ([1]*5, [[0]*5], [1]), ([1]*5, [[0, 0, -1, 2, 0]], [1]),
    ([1]*4, CHANGES, [1, 1]), ([1]*5, CHANGES, [1]),
    ([-1]*5, CHANGES, [1, 1]), ([1]*5, [[0, 0, -.5, .5, .5]], [1])
])
def test_invalid(x, changes, f):
    with pytest.raises(ValueError):
        advance(x, changes, f, FORMULA)
