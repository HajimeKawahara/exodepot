import numpy as np
import pytest
from bias import adjust


def test_single_ball():
    # Isotropic residual design. The correction is parallel to the response.
    for r in [0., .1, .6, .99, 1., 10.]:
        d = np.array([[.3, .4]])
        a = adjust(d, np.eye(2), 1., r, 1., tol=1.e-10)
        u = min(.5, r/np.sqrt(1.-r*r)) if r < 1. else .5
        expected = np.hypot(1., u)+r*(.5-u)
        assert a['lower']-1.e-10 <= expected <= a['upper']+1.e-10
        assert a['upper']-a['lower'] < 1.e-7


def test_signed_contrast():
    rng = np.random.default_rng(134)
    for _ in range(15):
        A = rng.normal(size=(25, 3))
        B = rng.normal(size=(25, 8))
        z = 1.96
        f = rng.normal(size=3)
        w = A@np.linalg.solve(A.T@A, f)
        Z = B-A@np.linalg.lstsq(A, B, rcond=None)[0]
        a = adjust((w@B).reshape(4, 2), Z.T@Z, w@w, .2, z)
        v = w-Z@a['correction']
        np.testing.assert_allclose(v@A, f, atol=1.e-12)
        np.testing.assert_allclose(np.linalg.norm(v), a['error'])
        # Independent angle grid within each disk.
        t = np.linspace(0., 2*np.pi, 12001)
        g = (v@B).reshape(4, 2)@np.array([np.cos(t), np.sin(t)])
        np.testing.assert_allclose(a['bias'], .2*g.max(axis=1).sum(), atol=1.e-10)
        assert -1.e-10 <= a['upper']-a['lower'] < 2.e-6


def test_alias():
    a = adjust([[3., 4.], [5., 12.]], np.zeros((4, 4)), 4., .5, 2.)
    np.testing.assert_allclose([a['lower'], a['upper']], 13.)


def test_invalid():
    for k in [np.eye(1), np.diag([1., -1.]), np.array([[1., 0.], [1., 1.]])]:
        with pytest.raises((ValueError, np.linalg.LinAlgError)):
            adjust([[1., 0.]], k, 1., 1., 1.)
