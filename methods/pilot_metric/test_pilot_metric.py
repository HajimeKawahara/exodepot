import numpy as np
import pytest
from scipy.linalg import eigvalsh

from pilot_metric import pilot_metric


def test_holdout():
    f = np.array([np.eye(2), np.diag([1, 10000])])
    inv, v = pilot_metric(f, [1, 0])
    np.testing.assert_array_equal(inv, f[0])
    np.testing.assert_array_equal(v, [[1, 1], [1, 10000]])
    inv, v = pilot_metric(f)
    np.testing.assert_allclose(inv, np.diag([1, 2/10001]), rtol=1e-13)
    np.testing.assert_allclose(v, [[2/10001, 1], [1, 20000/10001]], rtol=1e-13)


def test_congruence():
    rng = np.random.default_rng(2027)
    x = rng.normal(size=(7, 5, 5))
    f = x @ x.swapaxes(1, 2) + .1*np.eye(5)
    w = np.arange(7)
    mass = np.average(f, axis=0, weights=w)
    exact = np.array([eigvalsh(a, mass) for a in f])
    t = np.eye(5) + .2*rng.normal(size=(5, 5))
    for a, m in [(f, mass), (t.T @ f @ t, t.T @ mass @ t)]:
        inv, v = pilot_metric(a, w)
        np.testing.assert_allclose(m @ inv, np.eye(5), atol=1e-12, rtol=0.)
        np.testing.assert_allclose(v, exact, atol=1e-12, rtol=0.)
        assert np.all(v[:, -1]*w/w.sum() <= 1+1e-12)


def test_invalid():
    f = np.eye(2)[None]
    for bad in [[], f[0], f[:, :, :1], f*1j, f*np.nan, [[[1., .5], [0., 1.]]]]:
        with pytest.raises(ValueError):
            pilot_metric(bad)
    for bad in [[0], [-1], [np.nan], [1, 1]]:
        with pytest.raises(ValueError):
            pilot_metric(f, bad)
    with pytest.raises(np.linalg.LinAlgError):
        pilot_metric([np.eye(2), np.diag([0., 1.])], [1., 0.])
