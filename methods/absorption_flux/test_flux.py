import numpy as np
import pytest

from flux import sensitivity, variation


def test_random_layers():
    rng = np.random.default_rng(52)
    dx = 1.4
    x = dx*np.arange(33)

    def translate(s, shift):
        return np.interp(x-shift, x, np.sqrt(s), left=0., right=0.)**2

    for _ in range(200):
        s = rng.random((5, len(x)))**4
        s[:, [0, -1]] = 0.
        a, b = rng.uniform(-5., 5., (2, 5))
        t, y = [sum(translate(v, h) for v, h in zip(s, shifts)) for shifts in (a, b)]
        w = rng.normal(size=len(t))
        cost = variation(s, dx) @ abs(a-b)
        change = w @ (np.exp(-t)-np.exp(-y))
        budget = sensitivity(w, t)*cost
        assert change <= budget <= sensitivity(w)*cost


def test_subpixel_extremum():
    # Translating this spike by eps removes 2*eps - eps**2 from the center.
    assert variation([0., 1., 0.], 1.) == 2.
    assert variation([1.], 2.) == 1.
    assert variation([0., 0.], 1.) == 0.
    dx = 1e-5
    t = 1e-5
    gain = np.exp(-t*(1-dx)**2) - np.exp(-t)
    bound = sensitivity([-1.], [t]) * variation([t], 1.) * dx
    assert .9999 * bound < gain <= bound


def test_saturation():
    w = [[1., -1.], [0., -2.]]
    np.testing.assert_allclose(sensitivity(w), [2., 2.])
    np.testing.assert_allclose(sensitivity(w, [0., 2.]), [1., 0.] + np.array([.5, 1.])*(1-np.exp(-2.)))
    assert sensitivity([-1.], [0.]) == 0.


def test_checks():
    for t in ([], [-1.], [np.nan]):
        with pytest.raises(ValueError):
            variation(t, 1.)
    with pytest.raises(ValueError):
        variation([0.], 0.)
    with pytest.raises(ValueError):
        sensitivity([np.inf])
