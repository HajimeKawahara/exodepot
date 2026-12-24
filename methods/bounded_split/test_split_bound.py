"""Synthetic examples with exhaustive independent checks."""
from itertools import product

import jax
import numpy as np
import pytest
from methods.bounded_split.split_bound import best_split


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def test_pruning():
    fragments = np.array([[1, 1, 0, 0], [1, 0, 1, 0]]).T
    j, x, g, c, p = best_split([0, 0, 1, 1], np.ones((4, 1)), fragments, [0, 0], 0, 1)
    assert j == 0 and np.isnan(g[1])
    np.testing.assert_allclose(x, [1, 0], atol=1.e-12)
    np.testing.assert_allclose([c, p], [[1, 0], [1, 0]], atol=1.e-12)


def test_saturated():
    A = np.array([[1]*5, [0, 1, 1, 1, 0]]).T
    B = np.array([[1, 0, 0, 0, 0], [1, 1, 0, 1, 0], [0]*5, [0, 0, 0, 1, 0]]).T
    j, x, g, c, p = best_split([-3, -1, 0, 1, 1], A, B, [0, 0, 1, 1], 0, 1)
    assert p.argmax() == 0 and j == 3
    np.testing.assert_allclose(x, [0, 0, 1], atol=1.e-12)
    np.testing.assert_allclose([g[0], g[j]], [.25, 1.])


def residual(y, A, lo, hi):
    # Enumerate faces including corners. Use ordinary least squares inside each.
    values = []
    for face in product([0, 1, 2], repeat=A.shape[1]):
        free = np.array(face) == 0
        x = np.choose(face, [np.zeros_like(lo), lo, hi])
        x[free] = np.linalg.lstsq(A[:, free], y-A@x, rcond=None)[0]
        if np.all((x >= lo) & (x <= hi)):
            values.append(np.sum((y-A@x)**2))
    return min(values)


def test_bounds():
    rng = np.random.default_rng(19)
    parent = [0, 1, 0, 0, 1, 1]
    lo, hi = np.array([-.1, .2]), np.array([.3, .8])
    for trial in range(6):
        y = rng.normal(size=8)
        A = rng.normal(size=(8, 2))
        B = rng.normal(size=(8, len(parent)))
        if trial % 2:
            A[:, 1] = A[:, 0]
        B[:, 0] = A[:, 1]
        j, x, g, c, _ = best_split(y, A, B, parent, lo, hi)
        base = residual(y, A, lo, hi)
        exact = []
        for i, k in enumerate(parent):
            D = np.column_stack((A, B[:, i]))
            D[:, k] -= B[:, i]
            a, b = np.append(lo, lo[k]), np.append(hi, hi[k])
            exact.append(base-residual(y, D, a, b))
            if i == j:
                assert np.all((x >= a) & (x <= b))
                assert base-np.sum((y-D@x)**2) == pytest.approx(g[j], abs=1.e-10)
        assert g[j] == pytest.approx(max(exact), abs=1.e-10)
        assert np.all(c >= np.array(exact)-1.e-10) and max(c) <= g[j]+1.e-10
        checked = np.isfinite(g)
        np.testing.assert_allclose(g[checked], np.asarray(exact)[checked], atol=1.e-10)


def test_invalid():
    for k, h in [([-1], 1), ([1], 1), ([0.], 1), ([0], 0), ([0], np.inf)]:
        with pytest.raises(ValueError):
            best_split([1], [[2]], [[1]], k, 0, h)
    with jax.enable_x64(False), pytest.raises(ValueError, match="float64"):
        best_split([1], [[2]], [[1]], [0], 0, 1)
