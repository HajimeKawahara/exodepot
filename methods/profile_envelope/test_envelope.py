import numpy as np
import pytest

from envelope import profile_envelope


def shifted(a, s):
    return (np.roll(a, s, axis=1) + np.roll(a, -s, axis=1)) / 2


def test_known_optimum():
    a = np.array([[0, 0, 0.1, 1, 0.1, 0, 0]])
    b = 2 * shifted(a, 1)
    # The value at index 2 requires total weight >= 2.
    w = profile_envelope(a, b, [0, 1], 1)
    np.testing.assert_allclose(w, [0, 2], rtol=1e-10, atol=1e-13)
    assert profile_envelope(a, b, [0], 1)[0] >= 9.99
    np.testing.assert_allclose(profile_envelope(a * 1e308, b * 1e308, [0, 1], 1), w)


def test_translated_mixture():
    x = np.arange(-60, 61)
    a = np.exp(-0.5 * (x / np.array([[4], [7], [11]])) ** 2)
    b = 0.2 * np.roll(a, -6, axis=1) - 0.05 * a
    s = np.arange(0, 20, 2)
    w = profile_envelope(a, b, s, 38)
    assert np.all(w >= 0)
    cover = sum(c * shifted(a, k) for c, k in zip(w, s))
    assert np.min((cover - b)[:, 22:99]) >= -1e-14
    # Independently translate, then sum different nonnegative components.
    rng = np.random.default_rng(354)
    g = rng.uniform(size=(3, 35))

    def mix(p):
        return sum(np.convolve(row, coeff, "same") for row, coeff in zip(p, g))

    assert np.max(mix(b)[39:82]) <= w.sum() * np.max(mix(a)) + 1e-13
    assert w.sum() <= 0.4 + 1e-9


def test_no_positive_excess():
    a = np.ones((2, 9))
    np.testing.assert_array_equal(profile_envelope(a, -a, [0, 2], 2), [0, 0])


def test_bad_support_and_offsets():
    a = np.ones((1, 9))
    for s in ([0, 3], [0, 1, 1], [1], [0.0, 1.5]):
        with pytest.raises(ValueError):
            profile_envelope(a, a, s, 2)
    with pytest.raises(ValueError):
        profile_envelope(a * 0, a, [0, 2], 2)
