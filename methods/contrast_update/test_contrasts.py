import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from contrasts import directions, update


def test_native_recovery_and_conditional_deletion():
    # Independent native errors, with the first orthonormal coordinate binned.
    b = np.ones((1, 3)) / np.sqrt(3)
    t = np.array([[1, -1, 0], [1, 1, -2]]) / np.sqrt([[2], [6]])
    w = directions(t, [[1, 0, 0], [0, 1, 0]])
    c = w @ w.T
    assert_allclose(w @ b.T, 0, atol=1e-14)
    assert_allclose(c, [[1, -0.5], [-0.5, 1]])
    y = np.array([1.0, -1.0, 2.0])
    draws = np.array([[1.0, 1.0, 1.0], [0.0, -1.0, 0.0], [2.0, 0.0, 3.0]])
    prior = np.log([0.1, 0.2, 0.7])
    base = prior - 0.5 * (((draws - y) @ b.T) ** 2).sum(1)
    native = prior - 0.5 * ((draws - y) ** 2).sum(1)
    args = w @ y, draws @ w.T, c
    full = update(base, *args, reference=native)
    assert_allclose(full.log_weights, native - logsumexp(native), rtol=0, atol=1e-13)
    assert_allclose(full.kl, 0.0, atol=1e-13)
    expected = multivariate_normal.logpdf((draws - y) @ w.T, cov=c)
    assert_allclose(full.log_change, logsumexp(base + expected) - logsumexp(base))
    direct = update(base, *args, keep=[1])
    deleted = update(full.log_weights, *args, keep=[1], from_full=True)
    assert_allclose(deleted.log_weights, direct.log_weights, atol=1e-13)
    assert_allclose(full.log_change + deleted.log_change, direct.log_change, atol=1e-13)
    assert_allclose(update(base, *args, keep=[1, 0]).log_weights, full.log_weights)
    assert_allclose(update(base, *args, keep=[]).log_change, 0.0, atol=1e-14)


def test_poor_overlap():
    out = update([0.0, 0.0, 0.0], [0.0], [[0.0], [12.0], [-12.0]], [[1.0]], reference=[0.0] * 3)
    assert out.ess < 1.01 and out.peak > 0.99 and out.kl > 40


def test_dependent_directions():
    with pytest.raises(ValueError, match="no resolved"):
        directions([[1.0, -1.0]], [[1.0, 1.0]])
    for rho in (1.0, 1.0 - 1e-14):
        with pytest.raises(ValueError, match="dependent"):
            update([0.0], [0.0, 0.0], [[1.0, 2.0]], [[1.0, rho], [rho, 1.0]])
    with pytest.raises(ValueError, match="distinct"):
        update([0.0], [0.0], [[1.0]], [[1.0]], keep=[0, 0])
