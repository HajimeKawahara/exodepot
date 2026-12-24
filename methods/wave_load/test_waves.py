import numpy as np
import pytest

from waves import drive, load


def test_direct_transfer():
    rng = np.random.default_rng(7)
    for _ in range(80):
        k = rng.uniform(.5, 2., 5) + 1j*rng.uniform(0., .2, 5)
        d = rng.uniform(.1, .9, 5)
        end = 1.2 - .1j
        y, loss, out = load(k, d, end)
        state = [1., y]
        flux = [y.real]
        for q, h in zip(k, d):
            c, s = np.cos(q*h), 1j*np.sin(q*h)
            state = np.array([[c, s/q], [s*q, c]]) @ state
            flux.append((state[0].conj()*state[1]).real)
        np.testing.assert_allclose(state[1]/state[0], end, atol=2e-13, rtol=0)
        np.testing.assert_allclose(loss, -np.diff(flux), atol=2e-13, rtol=0)
        np.testing.assert_allclose(out, flux[-1], atol=2e-13, rtol=0)


def test_limits():
    y, loss, out = load([2., 1.], [np.pi/4, 0.])
    np.testing.assert_allclose([y, *loss, out], [4., 0., 0., 4.], atol=1e-14)
    y, loss, out = load([3.+2j], [500.])
    np.testing.assert_allclose([y, *loss, out], [3.+2j, 3., 0.])


def test_driver():
    np.testing.assert_allclose(drive(2.+1j, 5.-1j, 8.), [2., 28., 14.])
    np.testing.assert_allclose(drive(1.+1j, 2.+3j, 1.), [1., 3., 5.])


def test_invalid():
    for k, d in (([], []), ([1.], []), ([1.], [-1.]), ([1.-.1j], [1.])):
        with pytest.raises(ValueError):
            load(k, d)
    with pytest.raises(ValueError):
        drive(0., 1., 1.)
