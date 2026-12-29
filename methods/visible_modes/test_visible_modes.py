import numpy as np
import pytest

from visible_modes import visibility


def test_equator():
    k = visibility(np.pi/2, np.pi/2, 4)
    np.testing.assert_allclose(k, [1/np.pi, .25, 1/(3*np.pi), 0., -1/(15*np.pi)],
                               atol=4e-16)


def test_constant_hidden_and_always_visible():
    theta = np.array([0., .2, .7, np.pi])
    k = visibility(theta, 0., 5)
    np.testing.assert_allclose(k[:, 0], np.maximum(np.cos(theta), 0.))
    np.testing.assert_array_equal(k[:, 1:], 0.)
    np.testing.assert_array_equal(visibility(np.pi-theta, np.pi, 5)[:, 1:], 0.)
    np.testing.assert_array_equal(visibility(np.pi, 2., 5)[1:], 0.)
    k = visibility(theta, .4, 2)
    np.testing.assert_allclose(k[:-1, 1], np.sin(theta[:-1])*np.sin(.4)/2, atol=1e-16)
    np.testing.assert_array_equal(k[:, 2], 0.)
    np.testing.assert_array_equal(k[-1], 0.)


def test_full_turn_cubic():
    # mu = (3 + cos(alpha))/4 stays positive. Expand mu**3 in cosines.
    k = visibility(np.pi/6, np.pi/6, 6, (2., -1.))
    np.testing.assert_allclose(k, np.array([252, 111, 18, 1, 0, 0, 0])/512,
                               rtol=3e-15, atol=0.)


def test_direct_rotating_disk():
    rng = np.random.default_rng(34)
    theta, phi = rng.uniform([0., 0.], [np.pi, 2*np.pi], (17, 2)).T
    weight = rng.normal(size=17)
    inc = 1.1
    m = np.arange(7)
    ell = 2*np.pi*np.arange(65536)/65536
    mu = np.maximum(0., np.cos(inc)*np.cos(theta)
                    + np.sin(inc)*np.sin(theta)*np.cos(phi - ell[:, None]))
    curve = (mu * (1 - .8*(1-mu) + .1*(1-mu)**2)) @ weight
    ref = np.fft.ifft(curve)[:len(m)]
    k = visibility(theta, inc, 6, (.8, -.1))
    pred = weight @ (k * np.exp(1j*phi[:, None]*m))
    np.testing.assert_allclose(pred, ref, atol=5e-10, rtol=0.)


def test_inputs():
    for t, i, m in ((-.1, 1, 2), (0, np.nan, 2), (0, 0, -1), (0, 0, 1.5)):
        with pytest.raises(ValueError):
            visibility(t, i, m)
