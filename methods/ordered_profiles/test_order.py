import numpy as np
import pytest
from scipy.optimize import linprog
from order import ordered_profile


def test_linear_program_and_certificate():
    rng = np.random.default_rng(682)
    for n in (0, 1, 3, 6, 11):
        v = np.arange(-n, n + 1)
        eye = np.eye(len(v))
        for m in range(n + 2):
            d = np.abs(v[:, None] - [-m, m])
            i, j = np.where(np.all(d[:, None] <= d[None, :], axis=2))
            weights = rng.normal(size=(4, len(v)))
            values, masks = ordered_profile(weights, m)
            assert (masks[:, i] >= masks[:, j]).all()
            for row, val, mask in zip(weights, values, masks):
                res = linprog(-row, eye[j] - eye[i], np.zeros(len(i)), bounds=(0, 1))
                assert res.success
                np.testing.assert_allclose([val, row @ mask], -res.fun, atol=1e-12)


def test_ties_and_opposite_tails():
    w = np.array([[1, 2, -4, 2, 1], [4, -1, -2, 0, 2]])
    np.testing.assert_array_equal(ordered_profile(w, 0)[0], [2, 3])
    np.testing.assert_array_equal(ordered_profile(w, 2)[0], [6, 6])
    values, masks = ordered_profile(w, 1)
    np.testing.assert_array_equal(values, [4, 3])
    np.testing.assert_array_equal((masks * w).sum(-1), values)


def test_batch_and_sign():
    a = np.arange(21).reshape(3, 1, 7)
    v, m = ordered_profile(a, np.int64(2))
    np.testing.assert_array_equal(v, a.sum(-1))
    assert m.shape == a.shape and m.dtype == bool
    np.testing.assert_array_equal(ordered_profile(-a, 1)[0], np.zeros((3, 1)))
    val, mask = ordered_profile([-3], 0)
    assert val == 0 and not mask[0]


def test_invalid():
    for w in (1, [], [1, 0], [np.nan], [np.inf], [1j], [1e308]):
        with pytest.raises(ValueError):
            ordered_profile(w, 0)
    for radius in (-1, 0.5, True):
        with pytest.raises(ValueError):
            ordered_profile([1], radius)
