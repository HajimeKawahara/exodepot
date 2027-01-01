"""Analytic, quadrature and closure checks on synthetic currents."""
import numpy as np
import pytest
from scipy.integrate import quad
from methods.azimuthal_exchange.exchange import currents, generator


def test_cosine():
    x = np.array([-2., -.7, 0., .2, 4.])
    a = np.array([1., 1., -1., .4, 0.])
    p, m = currents(x, a)
    np.testing.assert_allclose(p-m, x, atol=3e-16)
    for i, (v, y) in enumerate(zip(x, a)):
        t = np.arccos(-v/abs(y)) if abs(v) < abs(y) else np.pi
        z = quad(lambda s: max(0., v+abs(y)*np.cos(s)), 0., np.pi, points=[t])[0]/np.pi
        np.testing.assert_allclose(p[i], z, rtol=2e-14)
    np.testing.assert_allclose(currents(0., 2.), [2/np.pi]*2)


def test_grazing():
    d = 2.**-45
    p, m = currents(1-d, 1.)
    np.testing.assert_allclose(m, (2*d)**1.5/(3*np.pi), rtol=1e-13)
    assert p-m == 1-d
    assert currents(-2., 2.) == (0., 2.)
    assert currents(0., 0.) == (0., 0.)


def test_cycle_and_equilibrium():
    w = np.array([1., 2., 3.])
    p, m = currents(1., 2.)
    f = np.roll(np.eye(3), 1, axis=0)
    q = generator(w, p*f + m*f.T)
    np.testing.assert_allclose(q @ np.ones(3), 0., atol=1.e-15)
    np.testing.assert_allclose(w @ q, 0., atol=1.e-15)
    np.testing.assert_allclose(q @ [1.,0.,0.], [-p-m, p/2, m/3])
    np.testing.assert_array_equal(generator([1.], [[0.]]), [[0.]])


@pytest.mark.parametrize("w,f", [([1,2], [[0,1],[0,0]]), ([1,0], [[0,1],[1,0]]),
                                 ([1,2], [[0,-1],[-1,0]]), ([1], [[1]]),
                                 ([1], [[0,0]]), ([1], [[np.nan]])])
def test_invalid(w, f):
    with pytest.raises(ValueError):
        generator(w, f)


def test_domain():
    for v in [1j, np.inf, np.nan, "2"]:
        with pytest.raises(ValueError):
            currents(v, 1.)
    with pytest.raises(ValueError):
        generator([1.], [[0.]], rtol=-1.)
