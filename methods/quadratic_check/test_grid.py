import itertools
import numpy as np
import pytest

from methods.quadratic_check.grid import lower_minimum


def test_interpolation_correction():
    # The optimum is halfway between grid points.
    r = lower_minimum([[-1., 1.]], {}, 2)
    np.testing.assert_allclose([r["lower"], r["grid"]], [-.25, 0.])
    r = lower_minimum([[0., -1.], [2., 0.]], {}, 1)
    assert r["lower"] == -3.


def test_curvature_inside_edge():
    # x**2 * (y - y**2) has a positive curvature coefficient of at most 1/4.
    r = lower_minimum([[0, 0], [0, 0]], {(0, 1): [[0, 0], [1, -1]]}, 2)
    assert r["grid"] == -2.
    assert r["gap_allowance"] == .0625


def test_linear_and_frustrated():
    term = [[1., 0.], [0., 0.]]
    r = lower_minimum([[1., 0.], [1., 0.]], {(0, 1): term}, 2)
    assert r["lower"] == -1.
    # Inconsistent edge choices. True minimum -1, lower bound -3.
    r = lower_minimum(np.zeros((3, 2)), {ij: term for ij in itertools.combinations(range(3), 2)})
    assert r["lower"] == -3.


def test_dense():
    rng = np.random.default_rng(97)
    u = np.linspace(-1., 1., 141)
    g = np.c_[u, u*u]
    for _ in range(8):
        a = rng.normal(size=(2, 2))
        c = rng.normal(size=(2, 2))
        dense = (g @ c @ g.T + (g @ a[0])[:, None] + (g @ a[1])[None, :]).min()
        for k in (1, 5, 9):
            r = lower_minimum(a, {(0, 1): c}, k)
            assert r["lower"] <= dense + 1.e-11
            np.testing.assert_allclose(r["grid"], r["solver"], atol=1.e-10, rtol=0.)


def test_rejection():
    a = [[0, 1], [1, 2]]
    for k in [-1, 0, 2.1]:
        with pytest.raises(ValueError):
            lower_minimum(a, {}, k)
    for p in [{(1, 0): a}, {(0, 1): [1, 2]}, {(0, 2): a},
              {(0, 1): np.ones((2, 2))*np.inf}]:
        with pytest.raises(ValueError):
            lower_minimum(a, p)
    for b in [[], [[1, 2, 3]], [[1j, 2]], [[1, np.nan]]]:
        with pytest.raises(ValueError):
            lower_minimum(b, {})
