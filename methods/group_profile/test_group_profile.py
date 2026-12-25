import numpy as np
import pytest

from group_profile import profile


def test_batch_and_zero_radius():
    g = np.array([[[3., 4.], [0., 2.]], [[.4, .1], [-2., 3.]]])
    p = profile(np.eye(4), g, [1., 0.])
    np.testing.assert_allclose(p["weights"], [[[.6, .8], [0., 0.]],
                                             [[.4, .1], [0., 0.]]])
    for key in ("lower", "upper"):
        np.testing.assert_allclose(p[key], [9., .17])


def test_flat():
    p = profile(np.zeros((4, 4)), [[0., 0.], [0., .1]], [3., 2.])
    assert p["iterations"] == 1
    np.testing.assert_allclose([p["upper"], p["lower"]], .4)


def test_singular():
    p = profile([[1., 1.], [1., 1.]], [[2.], [2.]], [1., 3.])
    np.testing.assert_allclose(p["weights"].sum(), 2.)
    np.testing.assert_allclose([p["upper"], p["lower"]], 4.)


def test_correlated_and_early_exit():
    # Prescribe the constrained optimum and its nonnegative multipliers.
    rng = np.random.default_rng(1)
    B = rng.normal(size=(20, 12))
    K = B.T@B
    x = rng.normal(size=(4, 3))
    r = np.linalg.norm(x, axis=1)+[0., 1., 0., 0.]
    g = (K@x.ravel()).reshape(x.shape)+np.array([.2, 0., 1., 4.])[:, None]*x
    gain = 2.*np.sum(x*g)-x.ravel()@K@x.ravel()
    for limit in (1, 2000):
        p = profile(K, g, r, maxiter=limit)
        w = p["weights"]
        assert np.all(np.linalg.norm(w, axis=1) <= r+1.e-14)
        assert p["lower"]-1.e-10 <= gain <= p["upper"]+1.e-10
        np.testing.assert_allclose(p["lower"], 2.*np.sum(g*w)-w.ravel()@K@w.ravel())
    assert p["upper"]-p["lower"] <= 1.e-7


def test_invalid():
    for K, g, r in (([[1.]], [1.], [1.]), ([[-1.]], [[1.]], [1.]),
                    ([[1.]], [[1.]], [-1.]), ([[1.]], [[np.nan]], [1.]),
                    ([[1., .5], [0., 1.]], [[1., 0.]], [1.])):
        with pytest.raises(ValueError):
            profile(K, g, r)
