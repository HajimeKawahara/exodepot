import numpy as np
import pytest

from agreement import disagreement


def test_cost_matches_two_independent_fits():
    rng = np.random.default_rng(19)
    a = rng.normal(size=(41, 6))
    b = rng.normal(size=(55, 6))
    x, y = rng.normal(size=41), rng.normal(size=55)

    def cost(X, v):
        e = v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
        return e @ e

    expected = cost(np.vstack([a, b]), np.r_[x, y]) - cost(a, x) - cost(b, y)
    q = disagreement(a.T @ a, a.T @ x, b.T @ b, b.T @ y)
    assert q.dof == 6
    np.testing.assert_allclose(q.chi2, expected, atol=1e-12)
    w = q.directions
    np.testing.assert_allclose(w.T @ a.T @ a @ w, np.diag(q.fractions), atol=1e-12)
    np.testing.assert_allclose(w.T @ b.T @ b @ w, np.diag(1-q.fractions), atol=1e-12)


def test_only_shared_modes():
    a = np.diag([4., 2., 0., 0.])
    b = np.diag([1., 0., 8., 0.])
    x, y = [12., 100., 0., 0.], [1., 0., -7., 0.]
    q = disagreement(a, x, b, y)
    assert q.dof == 1
    np.testing.assert_allclose(q.chi2, (3.-1.)**2 / (1./4 + 1.))
    np.testing.assert_allclose(disagreement(b, y, a, x).chi2, q.chi2)
    assert disagreement(b, y, 0*a, np.zeros(4)).dof == 0
    assert disagreement(0*a, np.zeros(4), 0*b, np.zeros(4)).dof == 0


def test_overlap_and_null_covariance():
    a = np.array([[2., 1.], [1., 3.]])
    b = np.diag([2., 1.e-9])
    x, y = a @ [5., -2.], b @ [5., -2.]
    q = disagreement(a, x, b, y)
    assert q.dof == 1 and q.chi2 < 1.e-20
    w, p = q.directions, q.fractions
    z = np.vstack([np.linalg.cholesky(a).T @ w * (1-p),
                   -np.linalg.cholesky(b).T @ w * p]) / np.sqrt(p*(1-p))
    np.testing.assert_allclose(z.T @ z, np.eye(q.dof), atol=1e-13)


def test_invalid_normals():
    for bad in (np.eye(3), [[1., 1.], [0., 1.]], -np.eye(2), [[1., 0.], [0., np.nan]]):
        with pytest.raises(ValueError):
            disagreement(bad, [0., 1.], np.eye(2), [0., 1.])
    with pytest.raises(ValueError):
        disagreement([[1.]], [1.], [[1.]], [0.], overlap=0.)
