import numpy as np
import pytest

from ratios import power_path


def test_exact_two_states():
    # Base mass (1, 1), likelihood (1, 9). Replicate exact probabilities.
    x = np.array([[0.] * (20 - k) + [np.log(9.)] * k for k in (10, 15, 18)])
    p = power_path([0, .5, 1], x.reshape(3, 2, 10), 5)
    expected = np.log([2., 2.5])
    np.testing.assert_allclose(p.increments, np.stack([expected] * 2, axis=1), atol=1e-14)
    np.testing.assert_allclose(p.increments.sum(0), np.log(5.), atol=1e-14)
    np.testing.assert_allclose(p.integral, np.log(9.) * (.5 + 4 * .75 + .9) / 6)
    assert abs(p.integral - np.log(5.)) > .001
    np.testing.assert_allclose(p.effective[0, 0], 40**2 / 100)
    np.testing.assert_allclose(p.peak[0, 0], 3 / 40)
    np.testing.assert_allclose(p.mcse[0, 0], np.sqrt(4 / 3 * 4 * (.125)**2))


def test_irregular_grid_and_shift():
    b = [0., .05, .6, 1.]
    x = np.random.default_rng(77).normal(size=(4, 2, 8))
    p = power_path(b, x, 2)
    q = power_path(b, x - 2000., 2)
    for side, sign in enumerate([1, -1]):
        expected = [sign * np.log(np.exp(sign * h * x[j + side]).mean())
                    for j, h in enumerate(np.diff(b))]
        np.testing.assert_allclose(p.increments[:, side], expected, atol=1e-14)
        np.testing.assert_allclose(q.increments[:, side] + 2000 * np.diff(b), expected, atol=1e-12)
    np.testing.assert_allclose(q.effective, p.effective, rtol=1e-12)


def test_input():
    for grid in ([0, .5, .5, 1], [.2, .5, 1], [0, np.nan, 1], [0, .6]):
        with pytest.raises(ValueError):
            power_path(grid, np.ones((len(grid), 2, 4)), 2)
    for x in (np.ones((2, 4)), np.ones((3, 4, 2)), np.full((2, 1, 4), -np.inf)):
        with pytest.raises(ValueError):
            power_path([0, 1], x, 2)
    with pytest.raises(ValueError):
        power_path([0, 1], np.ones((2, 1, 5)), 2)
