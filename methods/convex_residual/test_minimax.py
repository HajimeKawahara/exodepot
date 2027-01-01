from fractions import Fraction

import numpy as np
import pytest
from minimax import check, solve


def test_shared_fraction():
    r = solve([[6, -1], [2, -5]])
    assert r.lower <= Fraction(7, 2) <= r.upper
    assert r.upper - r.lower < 1e-12
    np.testing.assert_allclose(list(map(float, r.weights)), [3/8, 5/8])
    exact = check([[6, -1], [2, -5]], [1, -1], [3, 5])
    assert exact.lower == exact.upper == Fraction(7, 2)


def test_mixture_with_zero_residual():
    for rows in ([[0]], [[-1, 2], [1, -2], [0, 3]], [[0, 0], [0, 0]]):
        r = solve(rows)
        assert r.lower == 0 and r.upper < 1e-12


def test_single_template_and_units():
    for scale in (1., 1e20, 1e-18):
        r = solve([np.array([-3., 1.]) * scale])
        assert r.lower == r.upper == Fraction(3 * scale)


def test_independent_nonoptimal_certificate():
    r = check([["0.1", 0], ["0.5", 1]], [3, 2], [1, 3])
    assert r.lower == Fraction(3, 50)
    assert r.upper == Fraction(3, 4)
    assert check([[.1]], [1], [1]).lower > Fraction(1, 10)


def test_gaps_and_simplex():
    rng = np.random.default_rng(24)
    for rows in rng.normal(loc=1., size=(15, 11, 5)):
        r = solve(rows)
        assert sum(r.weights) == sum(map(abs, r.contrast)) == 1
        assert 0 <= r.upper - r.lower < 1e-8
        w = rng.dirichlet(np.ones(11), 21)
        assert np.all(np.max(abs(w @ rows), axis=1) >= float(r.lower))


@pytest.mark.parametrize("bad", [[], [[]], [[1], [2, 3]], [[np.nan]], [[1j]]])
def test_rows(bad):
    with pytest.raises((ValueError, TypeError)):
        solve(bad)


def test_certificate_domain():
    for dual, primal in (([0], [1, 1]), ([1], [0, 0]), ([1], [2, -1]), ([1, 1], [1, 2])):
        with pytest.raises(ValueError):
            check([[1], [2]], dual, primal)
