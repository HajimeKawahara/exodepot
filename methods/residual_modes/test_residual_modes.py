import numpy as np
import pytest

from residual_modes import residual_modes


def test_covariance_and_error():
    rng = np.random.default_rng(2026)
    design = rng.normal(size=(19, 4))
    root = rng.normal(size=(19, 11))
    u, var = residual_modes(design, root)
    assert u.shape == (19, 11)
    assert np.all(np.diff(var) < 0)
    residual = root-design @ np.linalg.lstsq(design, root, rcond=None)[0]
    np.testing.assert_allclose(u.T @ u, np.eye(11), atol=1e-13)
    np.testing.assert_allclose(design.T @ u, 0., atol=1e-13)
    np.testing.assert_allclose((u*var) @ u.T, residual @ residual.T, atol=2e-13)
    for k in (0, 3, 11):
        r = residual-u[:, :k] @ (u[:, :k].T @ residual)
        np.testing.assert_allclose(np.sum(r*r), var[k:].sum(), atol=2e-13)


def test_removed_variation_and_rotation():
    x = np.arange(8.)
    a = np.c_[x, np.ones(8)]
    v, s = residual_modes(a, a)
    assert v.shape == (8, 0) and not s.size
    v, s = residual_modes(a, np.eye(8))
    np.testing.assert_allclose(s, np.ones(6))
    q, t = residual_modes(a @ [[1., 3.], [2., 4.]], np.eye(8))
    np.testing.assert_allclose(t, s)
    np.testing.assert_allclose(q @ q.T, v @ v.T, atol=1e-13)


def test_empty_and_invalid_design():
    assert residual_modes(np.eye(3), np.eye(3))[1].size == 0
    np.testing.assert_allclose(residual_modes(np.empty((3, 0)), np.diag([1., 3., 0.]))[1], [9., 1.])
    for a in (np.ones((3, 2)), np.ones(3), np.eye(2), np.array([[np.nan], [0.], [1.]])):
        with pytest.raises(ValueError):
            residual_modes(a, np.eye(3))
