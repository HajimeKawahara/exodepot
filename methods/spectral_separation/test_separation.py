import numpy as np
import pytest
from numpy.testing import assert_allclose

from separation import separate


def test_full_family_and_feasible_upper():
    a = np.array([[3.0, 2.0, 2.0], [1.0, -1.0, 1.0]])
    b = np.array([[-1.0, 0.0], [-1.0, 1.0]])
    c = np.eye(2)
    r = separate(a, b, c, alternatives=[4 * c, 0.25 * c])
    assert r.status == "separated"
    assert_allclose(r.weights, [1.0, 0.0], atol=1e-7)
    assert_allclose(r.gap, 2.0, atol=1e-7)
    assert_allclose(r.upper, 2.0, atol=1e-7)
    assert_allclose(r.worst_sd, 2.0)
    for p in (r.mixture_a, r.mixture_b):
        assert p.min() >= 0
        assert_allclose(p.sum(), 1.0)
    pair = a @ r.mixture_a - b @ r.mixture_b
    assert_allclose(r.upper, np.linalg.norm(pair))
    assert_allclose(r.gap, min(r.weights @ a) - max(r.weights @ b))


def test_correlated_noise_and_continuum():
    c = np.array([[4.0, 1.0], [1.0, 2.0]])
    a = [[12.0, 4.0], [8.0, -1.0]]
    b = [[20.0, 8.0], [20.0, 9.0]]
    r = separate(a, b, c, nuisance=np.ones((2, 1)))
    assert_allclose(r.weights, [0.5, -0.5])
    assert_allclose(r.weights @ c @ r.weights, 1.0)
    assert_allclose(r.gap, 2.0)
    assert_allclose(r.gap, r.upper)


def test_overlap_and_unresolved():
    a = np.array([[1.0, -1.0], [0.0, 0.0]])
    b = np.array([[0.0, 0.0], [1.0, -1.0]])
    c = np.eye(2)
    assert separate(a, b, c, steps=1).status == "unresolved"
    for x, y in [(a, b), (a[:, :1], a[:, :1])]:
        r = separate(x, y, c)
        assert r.status == "overlap" and r.weights is None
        assert r.upper < 1e-7
    assert separate(a, b, c, nuisance=c).status == "overlap"


def test_bad_noise():
    with pytest.raises(ValueError, match="covariance"):
        separate([[1.0]], [[0.0]], [[1.0]], alternatives=[np.eye(2)])


def test_parallel_sloping_edges():
    a = [[3.0, 2.0], [1.0, -1.0]]
    b = [[-1.0, 0.0], [-1.0, 1.0]]
    r = separate(a, b, np.eye(2))
    assert_allclose(r.weights, np.array([2.0, -1.0]) / np.sqrt(5))
    # The lines 2x - y = 5 and 2x - y = -1 overlap along the tangent.
    assert_allclose([r.gap, r.upper], 6 / np.sqrt(5))
