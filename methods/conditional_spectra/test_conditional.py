import numpy as np
import pytest
from numpy.testing import assert_allclose

from conditional import Conditional


C = 0.4 ** np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
B = np.array([[0.5, 0.5, 0, 0], [0, 0.25, 0.5, 0.25]])
Y = np.array([2.0, 1.0, 4.0, -1.0])
M = np.array([1.0, 0.0, 3.0, 2.0])


def test_overlapping_bins_and_likelihood_partition():
    op = Conditional(C, B)
    assert (op.bin_rank, op.rank) == (2, 2)
    assert_allclose(op.T @ C @ B.T, 0, atol=1e-13)
    assert_allclose(op.T @ C @ op.T.T, np.eye(2), atol=1e-13)

    def ratio(r, r0, cov):
        return (r0 @ np.linalg.solve(cov, r0) - r @ np.linalg.solve(cov, r)) / 2

    bins, extra = op.log_ratio(Y, M, np.zeros(4))
    assert_allclose(bins, ratio(B @ (Y - M), B @ Y, B @ C @ B.T), atol=1e-12)
    assert_allclose(bins + extra, ratio(Y - M, Y, C), rtol=0, atol=1e-12)
    assert_allclose(B @ op.control(Y, M), B @ Y, atol=1e-13)
    assert_allclose(op.T @ op.control(Y, M), op.T @ M, atol=1e-13)


def test_gap_conditions_on_all_means():
    mask = np.array([True, False, False, False])
    op = Conditional(C, B, mask)
    assert op.rank == 1
    gain = np.linalg.solve(B @ C @ B.T, B @ C[:, mask]).T
    var = C[np.ix_(mask, mask)] - gain @ B @ C[:, mask]
    assert_allclose(op.mean(M, B @ Y), M[mask] + gain @ (B @ (Y - M)))
    assert_allclose(op.cov, var)
    assert_allclose(
        np.sum((op.T @ (Y - M)) ** 2), np.sum((Y[mask] - op.mean(M, B @ Y)) ** 2 / var)
    )
    assert_allclose(op.T @ C @ B.T, 0, atol=1e-13)


def test_detector_gap():
    bins = np.array([[0.5, 0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.5, 0.5]])
    mask = np.array([True, True, False, True, True])
    op = Conditional(np.eye(5), bins, mask)
    assert op.rank == 2
    assert_allclose(op.T[:, 2], 0.0, atol=1e-13)
    y = np.array([1.0, 2.0, 100.0, 3.0, 4.0])
    reference = np.zeros(5)
    model = np.array([-1.0, 0.0, 5.0, 2.0, -3.0])
    expected = 0.5 * np.sum((y**2 - (y - model) ** 2)[mask])
    assert_allclose(sum(op.log_ratio(y, model, reference)), expected, rtol=0, atol=1e-12)


def test_redundancy_and_zero_rank():
    op = Conditional(C, np.vstack([B, B[0]]))
    assert (op.bin_rank, op.rank) == (2, 2)
    assert_allclose(op.mean(M, op.bins @ Y), Conditional(C, B).mean(M, B @ Y))
    with pytest.raises(ValueError, match="inconsistent"):
        op.mean(M, [1, 2, 3])
    for c in (C, np.eye(4)):
        full = Conditional(c, np.eye(4))
        assert full.T.shape == (0, 4)
        assert full.log_ratio(Y, M, M)[1] == 0
        assert_allclose(full.mean(M, Y), Y)
    assert Conditional(C, B, np.zeros(4, bool)).rank == 0
    assert Conditional(C, np.empty((0, 4))).rank == 4


def test_bad_covariance():
    with pytest.raises(ValueError, match="symmetric"):
        Conditional(np.tril(C), B)
    with pytest.raises(np.linalg.LinAlgError):
        Conditional(np.zeros_like(C), B)
