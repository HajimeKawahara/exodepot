import numpy as np
import pytest

from scale_path import scale_path


def example():
    a = np.random.default_rng(310).normal(size=(33, 9))
    a[:, -1] = a[:, -2]
    return a


def test_direct_covariance():
    x = example()
    s = np.array([0., 0.01, 0.8, 4.])
    out, logdet = scale_path(x.T @ x, 4, s)
    for i, sd in enumerate(s):
        c = np.eye(len(x)) + (sd*x[:, 4:]) @ (sd*x[:, 4:]).T
        ref = x[:, :4].T @ np.linalg.solve(c, x[:, :4])
        np.testing.assert_allclose(out[i], ref, atol=2e-11, rtol=0.)
        np.testing.assert_allclose(logdet[i], np.linalg.slogdet(c)[1], atol=2e-11, rtol=0.)


def test_two_independent_scales():
    x = example()
    first, log1 = scale_path(x.T @ x, 6, [0.2])
    second, log2 = scale_path(first[0], 4, [1.5])
    scaled = x * [1., 1., 1., 1., 1.5, 1.5, 0.2, 0.2, 0.2]
    both, log12 = scale_path(scaled.T @ scaled, 4, [1.])
    np.testing.assert_allclose(second, both, atol=2e-12, rtol=0.)
    np.testing.assert_allclose(log1 + log2, log12, atol=2e-12, rtol=0.)


def test_zero_modes():
    gram = np.diag([3., 0., 0.])
    g, d = scale_path(gram, 1, [1., 5.])
    np.testing.assert_array_equal(g[:, 0, 0], [3., 3.])
    np.testing.assert_array_equal(d, [0., 0.])


def test_domain():
    for g in (np.eye(2, 3), [[1, 2], [0, 1]], [[1, 2], [2, 1]], np.diag([1., np.nan])):
        with pytest.raises(ValueError):
            scale_path(g, 1, [1.])
    for n, grid in [(0, [1.]), (2, [1.]), (1, []), (1, [-0.1]), (1, np.inf)]:
        with pytest.raises(ValueError):
            scale_path(np.eye(2), n, grid)
