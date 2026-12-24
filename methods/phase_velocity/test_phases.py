import numpy as np
import pytest
from phases import phase_velocity


def test_sine():
    e = np.linspace(-4., 4., 16)
    k = np.asarray(phase_velocity(e, [1., 2.]))
    assert k.shape == (2, 2, 15)
    np.testing.assert_allclose(k[:, 0], k[:, 1, ::-1], atol=1e-12)
    ref = np.diff(np.arcsin(np.clip(e / np.array([[1.], [2.]]), -1., 1.))) / np.pi
    np.testing.assert_allclose(k.mean(axis=1), ref, atol=1e-12)


def test_histogram():
    n = 200000
    sine = np.sin((np.arange(n) + .5) * np.pi / n)
    edges = np.r_[-2., -.91, -.6, -.02, .22, .88, .95, 2.]
    shape = np.array([1e-6, .3, 2., 12., 45.])
    k = np.asarray(phase_velocity(edges, 1., shape))
    np.testing.assert_allclose(k.sum(-1), 1., atol=1e-12)
    for i, b in enumerate(shape):
        for j, sign in enumerate((-1., 1.)):
            x = sign * np.tanh(b * sine) / np.tanh(b)
            ref = np.histogram(x, edges)[0] / n
            np.testing.assert_allclose(k[i, j], ref, atol=2.1 / n, rtol=0.)


def test_missing_mass():
    k = np.asarray(phase_velocity([0., 1.], 2.))
    np.testing.assert_allclose(k[:, 0], [0, 1/3], atol=1e-12)
    z = phase_velocity([-5., 0., 5.], [[1.], [3.]], [0., 2., 6.])
    assert z.shape == (2, 3, 2, 2)
    np.testing.assert_allclose(np.asarray(z).sum(-1), 1.)


def test_domain():
    for args in [([1], 2), ([0, 0], 1), ([0, 1], 0), ([0, 1], 1, -1),
                 ([0, np.nan], 3), ([0, 1], np.inf), ([0, 1], 1j)]:
        with pytest.raises(ValueError):
            phase_velocity(*args)
