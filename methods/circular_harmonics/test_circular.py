import numpy as np
import pytest
from circular import analyze, synthesize


def test_parseval_and_round_trip():
    a = np.random.default_rng(4).normal(size=(2, 5, 2, 17))
    m, z = analyze(a)
    np.testing.assert_allclose(synthesize(m, z), a, atol=3e-15)
    power = np.sum(abs(z)**2, axis=(-2, -1))
    reference = np.var(a, axis=-1).sum(axis=-1)
    np.testing.assert_allclose(power, reference, rtol=2e-14)


def test_handedness_phase_and_attenuation():
    def vector(t):
        return np.array([2 + np.cos(t) + 3*np.cos(2*t), np.sin(t) - 3*np.sin(2*t)])
    m, z = analyze(vector(2*np.pi*np.arange(7)/7))
    np.testing.assert_allclose(m, [2, 0], atol=2e-15)
    np.testing.assert_allclose(z, [[1, 0, 0], [0, 3, 0]], atol=2e-15)
    t = 2*np.pi*np.arange(32)/32
    np.testing.assert_allclose(synthesize(m, z, 32), vector(t), atol=5e-15)
    # Apply two distinct filters, each retaining only one handedness.
    h = np.diag([0.4*np.exp(0.5j), np.exp(-0.2j)])[:, :, None]
    y = synthesize(m, z*h, 32)
    a, b = t + 0.5, 2*t - 0.2
    expected = [[2 + 0.4*np.cos(a), 0.4*np.sin(a)],
                [2 + 3*np.cos(b), -3*np.sin(b)]]
    np.testing.assert_allclose(y, expected, atol=5e-15)


def test_reverse_phase():
    a = np.random.default_rng(5).normal(size=(2, 13))
    m, z = analyze(a)
    y = synthesize(m, np.conj(z[::-1]))
    np.testing.assert_allclose(y, a[:, -np.arange(13)], atol=2e-15)


def test_domain():
    for bad in [np.ones(3), np.ones((2, 4)), np.ones((2, 3))*1j,
                np.zeros((2, 1)), np.full((2, 3), np.nan)]:
        with pytest.raises(ValueError):
            analyze(bad)
    for m, z, n in [(0., [[0], [0]], 3), ([0j, 0], [[0], [0]], 3),
                    ([0, 0], [[np.inf], [0]], 3), ([0, 0], [[0], [0]], 2),
                    ([0, 0], [0], 3), ([0, 0], [[], []], 3)]:
        with pytest.raises(ValueError):
            synthesize(m, z, n)
