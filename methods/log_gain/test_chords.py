import numpy as np
import pytest

from methods.log_gain.chords import gain_chords


def test_upper():
    rng = np.random.default_rng(836)
    w = rng.normal(size=(576, 8))
    b = rng.uniform(0., 2., size=(1, 8))
    d = rng.uniform(.1, 3., size=w.shape)
    x = rng.random(size=d.shape) * d
    lo, hi = gain_chords(w, b, d, 1.7)
    for t in np.linspace(0., 1., 41):
        actual = w * np.log1p(b*x / (1. + b*1.7*t))
        assert np.max(actual - ((1.-t)*lo + t*hi)*x) < 2e-14


def test_midpoint_and_endpoints():
    a, b = gain_chords([-1, 1], .5, 0., 4.)
    np.testing.assert_allclose((a[0]+b[0])/2., -.25)
    np.testing.assert_allclose([a[1], b[1]], [.5, 1./6.])


def test_shared_continuum():
    w = np.array([-1., 1.])
    b = np.array([2., .5])
    a, z = gain_chords(w, b, .2, 1.)
    x = np.array([.1, .2])
    bound = max(a @ x, z @ x)
    for c in np.linspace(0., 1., 81):
        assert w @ np.log1p(b*x/(1.+b*c)) <= bound
    assert bound < np.maximum(a, z) @ x
    lo, hi = gain_chords(w, b, .2, 0.)
    np.testing.assert_array_equal(lo, hi)


def test_invalid():
    for args in [([], 0, 0, 0), (1, -1, 0, 0), (1, 1, -1, 0),
                 (1, 1, 1, -1), (1, 0, 0, [1]), (1, 0, np.nan, 1), (1j, 0, 0, 0)]:
        with pytest.raises(ValueError):
            gain_chords(*args)
