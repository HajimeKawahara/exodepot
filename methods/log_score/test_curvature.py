import numpy as np
import pytest

from curvature import box_upper, coefficients


def test_score():
    rng = np.random.default_rng(1986)
    for n in (3, 11, 21):
        k = 4
        P = rng.uniform(-.08, .08, size=(n, k))
        p = np.exp(rng.normal(size=n))
        R = np.linalg.qr(rng.normal(size=(n, n-2)))[0]
        W = np.sqrt(p)[:, None] * R
        Q = W @ W.T
        y = rng.normal(size=n)
        z = rng.uniform(-1., 1., size=k)
        x = rng.uniform(-1., 1., size=(500, k))
        h = np.abs(P).sum(1)
        m = P @ z
        e = Q @ (y - np.log1p(m))
        g = P.T @ (e/(1.+m))

        def score(v):
            return -np.sum(((y-np.log1p(v @ P.T)) @ W)**2, axis=-1)

        diff = score(x)-score(z)-2.*(x-z) @ g
        for t in (0., .4, .9):
            w = coefficients(e, p, -h, h, t)
            H = P.T @ (w[:, None]*P) - t*P.T @ Q @ P
            remainder = np.sum(((x-z) @ H)*(x-z), axis=1)
            assert np.max(diff-remainder) < 1.e-11
            assert remainder.max() <= box_upper(H, -1.-z, 1.-z) + 1.e-11


def test_box():
    assert box_upper(-np.eye(2), [-1., 0.], [1., 1.]) == 0.
    assert box_upper(np.eye(2), [0., 0.], [0., 0.]) == 0.
    # Include a fixed coordinate and strongly unequal scales.
    h = np.diag([2., -5., 1.e-4, 1.])
    value = box_upper(h, [-2., -9., -1., 0.], [1., 0., 100., 0.])
    np.testing.assert_allclose(value, 9., atol=1.e-12, rtol=0.)


def test_domain():
    for args in [(1., 0., -1., 0.), (1., -1., 0., 1.), (1., 1., 0., 0., 1.),
                 (np.nan, 0., 0., 0.), (1., 1., .2, .1), (1j, 1., 0., 0.)]:
        with pytest.raises(ValueError):
            coefficients(*args)
    with pytest.raises(ValueError):
        box_upper(np.eye(2), [0.], [1.])
    with pytest.raises(ValueError):
        box_upper(np.eye(1), [1.], [2.])
