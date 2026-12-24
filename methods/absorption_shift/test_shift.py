import numpy as np
import pytest
from shift import absorption_bound, shift_efficiency


def translate(depth, shift):
    v = np.arange(depth.size)
    return np.interp(v - shift, v, np.sqrt(depth), left=0, right=0)**2


def test_layers():
    rng = np.random.default_rng(234)
    v = np.arange(101)
    for _ in range(100):
        tau = 10**rng.uniform(-3, 3, (4, 3, 1)) * np.exp(
            -.5 * ((v - rng.uniform(30, 70, (4, 3, 1))) / 5)**2)
        tau[..., [0, -1]] = 0.
        c = rng.uniform(.2, 3, (4, 3))
        w = rng.normal(size=(4, v.size))
        d = rng.uniform(-7, 7, (4, 3))
        b = rng.uniform(-2, 2, (4, 3))
        def stack(offset):
            return np.array([sum(translate(y, u) for y, u in zip(t, z))
                             for t, z in zip(tau, offset)])
        rest = stack(b)
        moved = stack(b + d)
        energy = np.sum(c * (.3 * d)**2)
        eta = shift_efficiency(tau, .3, c).max(axis=-1)
        y = absorption_bound(rest, w, eta, [0, energy])
        assert abs(y[0] - np.sum(w * (1 - np.exp(-rest)))) < 1.e-11
        assert y[1] >= np.sum(w * (1 - np.exp(-moved))) - 1.e-10
        assert y[1] <= w.clip(0).sum() + 1.e-10


def test_one_mode_and_plateau():
    # At depth 1/2 the derivative is maximal in both directions.
    a = np.sqrt(2 / np.e)
    t = np.exp(-.5)
    e = np.array([[0., .001], [.75, .85]])
    y = absorption_bound([.5, .5], [1., 2.], 1., e)
    expected = np.minimum(3 * (1 - t) + a * np.sqrt(5 * e), 3.)
    expected[1] = 3 * (1 - t) + 2 * t + a * np.sqrt(e[1] - (t / a)**2)
    np.testing.assert_allclose(y, expected)
    assert np.isclose(absorption_bound([.5, .5], [1., 2.], 1., 1.), 3.)


def test_scaling_and_edges():
    x = np.array([1., 4., 1.])
    np.testing.assert_allclose(shift_efficiency(x, 2., .25), 4.)
    np.testing.assert_allclose(shift_efficiency(x / 3, 2., .25 / 3), 4.)
    np.testing.assert_allclose(absorption_bound(x, [-1, 1, 1], 0., [1., 10.]), 1 - np.exp(-4.))
    assert absorption_bound([0.], [-1.], 1., 3.) == 0.


def test_domain():
    for t, dx, c in [([], 1, 1), ([-1], 1, 1), ([1], 0, 1), ([1], 1, 0)]:
        with pytest.raises(ValueError):
            shift_efficiency(t, dx, c)
    for w, a, e in [([np.nan], 1, 1), ([1], -1, 1), ([1], 1, -1)]:
        with pytest.raises(ValueError):
            absorption_bound([1.], w, a, e)
