import numpy as np
import pytest

from price import gain


def test_random_depth_changes():
    rng = np.random.default_rng(1234)
    for _ in range(5000):
        depths, moved, eta = 10.**rng.uniform(-6, 4, size=(3, 5))
        weight = rng.normal()
        price = 10.**rng.uniform(-10, 2)
        cost = np.sum((np.sqrt(moved) - np.sqrt(depths))**2 / eta)
        observed = weight * (np.exp(-depths.sum()) - np.exp(-moved.sum()))
        mean = np.average(eta, weights=depths)
        upper = gain(depths.sum(), mean, eta.max(), weight, price)
        assert 0 <= upper <= abs(weight)
        assert observed <= upper + price * cost + 1.e-14


def test_layer_translation():
    x = np.arange(-60., 61.)
    rng = np.random.default_rng(42)
    for _ in range(100):
        tau = np.array([3., .01])[:, None] * np.exp(-(x / 8)**2)
        tau[:, [0, -1]] = 0.
        costs = np.array([.6, .04])
        eta = np.sum(np.diff(np.sqrt(tau), axis=1)**2, axis=1) / costs
        u = rng.uniform(-4, 4, len(costs))
        moved = sum(np.interp(x - v, x, np.sqrt(y), left=0, right=0)**2
                    for y, v in zip(tau, u))
        w = rng.normal(size=len(x))
        t = tau.sum(0)
        mean = (eta @ tau) / np.where(t, t, 1)
        price = .15
        upper = sum(gain(a, b, eta.max(), c, price) for a, b, c in zip(t, mean, w))
        assert w @ (np.exp(-t) - np.exp(-moved)) <= upper + price * (costs @ u**2)


def test_frozen_layer_and_empty_samples():
    assert gain(1., 0., 1., 1., 2.) == 0.
    assert gain(1., 0., 1., -1., .1) == 0.
    assert gain(0., 0., 1., -1., 1.) == 0.
    assert gain(0., 0., 1., 1., .1) >= 1 - np.exp(-1.) - .1
    shift = np.linspace(-.7, 1., 10001)
    exact = np.exp(-.5) - np.exp(-(np.sqrt(.5) + shift)**2) - shift**2
    assert exact.max() <= gain(.5, 1., 1., 1., 1.) < 1 / (2 * np.e)


def test_domain():
    for args in [(-1, 1, 1, 1, 1), (1, 2, 1, 1, 1), (1, 0, 1, 1, 0),
                 (1, -1, 1, 1, 1), (1, 1, 1, np.inf, 1)]:
        with pytest.raises(ValueError):
            gain(*args)
