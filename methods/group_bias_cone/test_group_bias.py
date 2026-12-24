import numpy as np
import pytest
from group_bias import contrast


def test_distinct_limits():
    # The first nuisance is observable. The second has no residual signature.
    for r in [0., .1, .8, 1., 4.]:
        fit = contrast([[.5], [-3.]], [[1., 0.]], 1., [r, .2], 1.)
        x = min(.5, r/np.sqrt(1.-r*r)) if r < 1. else .5
        expected = np.hypot(1., x)+r*(.5-x)+.6
        assert fit['lower']-1.e-8 <= expected <= fit['upper']+1.e-8
        assert fit['upper']-fit['lower'] < 1.e-7


def test_null_residual():
    fit = contrast([[1., -2.]], np.empty((0, 2)), 4., [.2], 2.)
    assert fit['upper'] == pytest.approx(4.+.2*np.sqrt(5.))
    assert fit['lower'] == pytest.approx(fit['upper'])


def test_rectangular_design():
    rng = np.random.default_rng(243)
    A = rng.normal(size=(25, 3))
    w = A@np.linalg.solve(A.T@A, np.array([1., -1., .2]))
    Q = np.linalg.qr(A, mode="complete")[0][:, 3:]
    B = rng.normal(size=(25, 12))
    B[:, -1] = B[:, 0]
    r = np.array([.4, 0., .8, 1.])
    Z = Q.T@B
    a = contrast((w@B).reshape(4, 3), Z, w@w, r, 1.645)
    u = w-Q@a['correction']
    p = a['dual']
    np.testing.assert_allclose(u@A, w@A)
    np.testing.assert_allclose(np.linalg.norm(u), a['error'])
    np.testing.assert_allclose(np.linalg.norm((u@B).reshape(4, 3), axis=1)@r, a['bias'], atol=1.e-12)
    assert np.all(np.linalg.norm(p, axis=1) <= r+1.e-12)
    assert np.linalg.norm(Z@p.ravel()) <= 1.645+1.e-12
    assert -1.e-9 < a['upper']-a['lower'] < 1.e-6


def test_invalid():
    for d, r in [([1., 1.], [1.]), ([[1., np.nan]], [1.]), ([[1., 1.]], [-1.]),
                 ([[1., 1.]], [.1, .2]), ([[1.j, 1.]], [1.])]:
        with pytest.raises(ValueError):
            contrast(d, np.eye(2), 1., r, 1.)
