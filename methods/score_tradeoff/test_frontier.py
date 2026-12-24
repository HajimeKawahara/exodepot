import numpy as np
import pytest
from scipy.optimize import linprog
from frontier import tradeoff


def test_segment():
    r = tradeoff([[0, 3], [4, 1]], [[1, 0], [1, 2]], [4, 6], 1.)
    np.testing.assert_allclose(r.mixture, [.75, .25])
    assert r.lower == r.upper == 2.5 and r.limiting_row == 1


def test_two_quadratic_gains():
    # Scores 1 - t^2 and 1 - (1-t)^2 on [0, 1].
    t = np.linspace(0., 1., 9)
    g = np.c_[1 - t**2, 1 - (1 - t)**2]
    for f in np.linspace(0., 1., 31):
        r = tradeoff(g, np.c_[1 - t, t], 1 - t * (1 - t), f)
        exact = 1 - (1 - np.sqrt(1 - f))**2
        assert r.lower <= exact + 1e-12 and exact <= r.upper + 1e-12
        v = r.mixture @ t
        assert 1 - v**2 >= f - 1e-12 and 1 - (1 - v)**2 >= r.lower - 1e-12


def test_simplex_comparison():
    rng = np.random.default_rng(11)
    for _ in range(16):
        g = rng.normal(size=(12, 2))
        w = rng.random(size=(9, 2))
        f = rng.uniform(g[:, 0].min(), g[:, 0].max())
        r = tradeoff(g, w, (w @ g.T).max(1), f)
        p = linprog(-g[:, 1], -g[:, :1].T, [-f], np.ones((1, 12)), [1])
        assert p.success and np.isclose(r.lower, -p.fun, atol=1e-9, rtol=0)
        assert r.lower <= r.upper and np.count_nonzero(r.mixture) <= 2
        assert (r.mixture @ g)[0] >= f - 1e-12


def test_unresolved_and_infeasible():
    r = tradeoff([[1, 2]], [[1, 1]], [4], 2)
    assert r.mixture is None and r.lower == -np.inf and r.upper == 2
    r = tradeoff([[1, 2]], [[1, 0]], [1], 2)
    assert r.mixture is None and r.upper == -np.inf
    r = tradeoff([[1, 2]], [[1, 0]], [1], 1)
    assert r.lower == 2 and r.upper == np.inf and r.limiting_row is None


def test_invalid_evidence():
    for w in ([[0, 0]], [[1, -1]], [[1, np.nan]], [[2, 1]], [[0, 1j]], [1, 1]):
        with pytest.raises(ValueError):
            tradeoff([[1, 2]], w, [3], 1)
    with pytest.raises(ValueError):
        tradeoff([[0, 1]], [[1, 1]], [2, 3], [0])
