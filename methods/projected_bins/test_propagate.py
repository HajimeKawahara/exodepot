import numpy as np
import pytest

from methods.projected_bins.propagate import covariance


@pytest.mark.parametrize("left_rank,right_rank", [(0, 0), (0, 2), (1, 0), (2, 3)])
def test_dense_projector(left_rank, right_rank):
    rng = np.random.default_rng(818)
    t, x, n = 7, 12, 5
    ids = rng.integers(-1, n-1, (t, x))
    w = rng.normal(size=(1, x))
    u = np.linalg.qr(rng.normal(size=(t, left_rank)))[0]
    v = np.linalg.qr(rng.normal(size=(x, right_rank)))[0]
    p = np.kron(np.eye(t)-u@u.T, np.eye(x)-v@v.T)
    h = np.stack([((ids == j)*w).ravel() for j in range(n)]) @ p
    out = covariance(ids, w, u, v, n)
    np.testing.assert_allclose(out, h@h.T, atol=2e-13, rtol=2e-13)
    np.testing.assert_array_equal(out[-1], 0.)


def test_demean():
    ids = np.array([[0, 0, 1, -1]])
    u, v = np.empty((1, 0)), np.full((4, 1), .5)
    out = covariance(ids, 1., u, v, 2)
    np.testing.assert_allclose(out, [[1., -.5], [-.5, .75]])
    np.testing.assert_array_equal(covariance(ids*0-1, 1., u, v, 2), 0.)


def test_invalid():
    a = np.array([[0, 1]])
    l, r = np.empty((1, 0)), np.eye(2)
    for labels, w, u, v, n in [(a, 1., l, r, 1), (a-2, 1., l, r, 2),
                             (a, np.inf, l, r, 2), (a, 1., l, r*2., 2),
                             (a, 1., r, r, 2), (a, 1j, l, r, 2),
                             (a*1., 1., l, r, 2)]:
        with pytest.raises(ValueError):
            covariance(labels, w, u, v, n)
