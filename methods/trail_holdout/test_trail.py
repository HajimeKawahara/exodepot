import numpy as np
import pytest
from trail import holdout


def design(u, v):
    return np.column_stack([np.kron(u, np.eye(len(v))), np.kron(np.eye(len(u)), v)])


@pytest.mark.parametrize("n,p", [(12, 17), (9, 8)])
def test_refit(n, p):
    rng = np.random.default_rng(n)
    u, v = rng.normal(size=(n, 3)), rng.normal(size=(p, 2))
    z = rng.normal(size=(4, n, p))
    h = (np.arange(p)[None, :] - np.arange(n)[:, None]) % p < 3
    x, y, t = design(u, v), z.reshape(4, -1).T.copy(), h.ravel()
    b = np.linalg.lstsq(x[~t], y[~t], rcond=None)[0]
    e = y - x @ b
    cov = np.eye(t.sum()) + x[t] @ np.linalg.pinv(x[~t].T @ x[~t]) @ x[t].T
    g = e[t].T @ np.linalg.solve(cov, e[t])
    err, result, logdet = holdout(z, u, v, h)
    np.testing.assert_allclose(err.reshape(4, -1).T, e, atol=1e-10)
    np.testing.assert_allclose(result, g, atol=1e-10)
    np.testing.assert_allclose(logdet, -np.linalg.slogdet(cov)[1], atol=1e-10)
    z[:, h] += 7.
    shifted, _, _ = holdout(z, u, v, h)
    np.testing.assert_allclose(z - shifted, y.T.reshape(z.shape) - err, atol=1e-10)


def test_two_way_and_deletion():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(2, 9, 10))
    u, v = np.ones((9, 1)), np.ones((10, 1))
    h = np.zeros((9, 10), bool)
    r, g, logdet = holdout(z, u, v, h)
    assert abs(logdet) < 1e-12
    np.testing.assert_allclose(g, 0.)
    np.testing.assert_allclose(r, z - z.mean(1, keepdims=True) - z.mean(2, keepdims=True)
                               + z.mean((1, 2), keepdims=True))
    for mask in [np.arange(9)[:, None] == 3, np.arange(10)[None, :] < 1,
                 (np.arange(9)[:, None] < 4) == (np.arange(10)[None, :] < 5)]:
        with pytest.raises(ValueError):
            holdout(z, u, v, h | mask)


def test_bad_inputs():
    z = np.ones((1, 4, 5))
    u, v = np.ones((4, 1)), np.ones((5, 1))
    h = np.zeros(z.shape[1:], bool)
    for args in [(z, u, v, h.T), (z, v, u, h), (z, u, v, h + 1),
                 (z * np.nan, u, v, h), (z, u, np.eye(5), h)]:
        with pytest.raises(ValueError):
            holdout(*args)
