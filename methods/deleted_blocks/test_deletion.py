import numpy as np
import pytest
from deletion import deleted_blocks


def direct(y, x, c, test):
    # Refit on the complement and condition the noise on those rows.
    keep = np.setdiff1d(np.arange(len(y)), test)
    a, b = c[np.ix_(keep, keep)], c[np.ix_(test, keep)]
    w = np.linalg.solve(a, x[keep])
    v = np.linalg.inv(x[keep].T @ w)
    beta = v @ w.T @ y[keep]
    h = np.linalg.solve(a, b.T).T
    d = x[test] - h @ x[keep]
    mean = h @ y[keep] + d @ beta
    cov = c[np.ix_(test, test)] - h @ b.T + d @ v @ d.T
    err = y[test] - mean
    q = err @ np.linalg.solve(cov, err)
    lp = -.5 * (q + np.linalg.slogdet(cov)[1] + len(test) * np.log(2 * np.pi))
    return err, cov, q, lp


@pytest.mark.parametrize("rho", [0., .8])
def test_refit(rho):
    t = np.arange(12)
    x = np.column_stack([np.ones(12), t / 10, np.sin(t)])
    c = rho ** abs(t[:, None] - t) + np.diag(1 + t / 4)
    y = np.random.default_rng(55).normal(size=12)
    blocks = [[4], [9, 2, 4], [8, 9, 10, 11]]
    result = deleted_blocks(y, x, np.linalg.cholesky(c), blocks)
    for block, pred in zip(blocks, result, strict=True):
        for a, b in zip(pred, direct(y, x, c, block), strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-12, atol=2e-12)


def test_no_leakage():
    x = np.ones((6, 1))
    y = np.arange(6.)
    y[2] = 100.
    pred, = deleted_blocks(y, x, np.eye(6), [[2, 3]])
    np.testing.assert_allclose(pred.error, y[2:4] - 2.5)
    np.testing.assert_allclose(pred.covariance, np.eye(2) + .25)


def test_unidentified():
    x = np.column_stack([np.ones(5), [1., 0., 0., 0., 0.]])
    with pytest.raises(ValueError, match="direction"):
        deleted_blocks(np.arange(5.), x, np.eye(5), [[0]])


@pytest.mark.parametrize("block", [[-1], [1, 1], [4], [], [2.5]])
def test_bad_indices(block):
    with pytest.raises(ValueError, match="indices"):
        deleted_blocks(np.arange(4.), np.ones((4, 1)), np.eye(4), [block])
