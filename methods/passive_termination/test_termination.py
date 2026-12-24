import numpy as np
import pytest

from termination import maximum


def direct(k, length, weight, phase, absorption):
    # Reference transfer uses unscaled sin and cos with real or passive end data.
    u = np.cos(phase)
    du = np.sin(phase) + 1j*absorption*u
    flux = (u.conj()*du).imag
    selected = 0.
    for q, l, w in zip(k[::-1], length[::-1], weight[::-1]):
        a, b = np.cos(q*l), np.sin(q*l)
        u, du = a*u-b*du/q, q*b*u+a*du
        new = (u.conj()*du).imag
        selected += w*(new-flux)
        flux = new
    return selected/flux


def test_all_phases():
    phase = np.linspace(0., np.pi, 50001)
    rng = np.random.default_rng(17)
    for _ in range(4):
        k = rng.uniform(.8, 3., 5) + 1j*rng.uniform(.1, .7, 5)
        length = rng.uniform(.1, 1., 5)
        weight = rng.uniform(0., 1., 5)
        best = maximum(k, length, weight)
        ref = direct(k, length, weight, phase, 0.)
        np.testing.assert_allclose(best, max(ref), atol=2.e-8, rtol=0)
        for absorption in [.02, 1., 30.]:
            assert np.max(direct(k, length, weight, phase, absorption)) <= best+1.e-10


def test_limits():
    k = np.array([2.+1j, 2.+1j, 2.+1j])
    np.testing.assert_allclose(maximum(k, [1.e-10]*3, .3), .3)
    np.testing.assert_allclose(maximum(k, [0., 1., .7], 1.), 1.)
    np.testing.assert_allclose(maximum(k, [800., 1., 2.], [0., 1., 1.]), 0.)
    np.testing.assert_allclose(maximum([.2, 1+.01j], [1., .1], [1., .4]), .4)
    # For two very thin layers the limiting profiles are linear functions.
    thin = maximum([1+.3j]*2, [1.e-18]*2, [0., 1.])
    np.testing.assert_allclose(thin, (2+np.sqrt(3))/4, rtol=1.e-12)
    expected = maximum(k, [2., 1., 2.], [0., 1., 1.])
    batch = maximum(k, [[1., 1., 3.], [2., 1., 2.]], [[0., 0., 1.], [0., 1., 1.]])
    np.testing.assert_allclose(batch, [expected]*2)


def test_invalid():
    for k, length, weight in [([], [], []), ([1], 2, .4), ([1+1j], 0, 1),
                              ([1-1j], 2, .5), ([1+1j], 2, -1),
                              ([1+1j], 1j, 1), ([1+1j], 2, np.nan)]:
        with pytest.raises(ValueError):
            maximum(k, length, weight)
