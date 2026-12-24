import numpy as np
import pytest
from methods.positive_balance.balance import positive_sum


def test_signed_cancellation():
    # Each witness needs x >= .7. Summing before clipping would give zero.
    l, h, x = positive_sum([[1]], [.8], [[1], [-1]], [.2, -.2], 0, 1, .01)
    np.testing.assert_allclose([l, h, x[0]], [.5, .5, .7], atol=1.e-7)


def test_mixed_cost():
    # x+y >= 1.3. Pay for y above .2 and twice as much for x above .4.
    l, h, x = positive_sum([[1., 1.]], [1.5], [[2., 0.], [0., 1.]], [.8, .2], 0, 1, .04)
    np.testing.assert_allclose([l, h], [.7, .7], atol=1.e-6)
    np.testing.assert_allclose(x, [.4, .9], atol=1.e-6)


def test_scalar_breakpoints():
    rng = np.random.default_rng(42)
    for _ in range(12):
        a = rng.normal(size=9)
        b = rng.normal(size=9)
        grid = np.r_[.1, .9, (b/a).clip(.1, .9)]
        truth = np.maximum(a*grid[:, None]-b, 0.).sum(1).min()
        l, h, x = positive_sum([[1.]], [.5], a[:, None], b, 0, 1, .16)
        assert l <= truth+1.e-9 and h >= truth-1.e-9 and h-l < 1.e-5
        assert .1-1.e-12 <= x[0] <= .9+1.e-12


def test_zero_and_invalid():
    assert positive_sum([[1]], [1], [[1]], [2], 0, 1, .1)[:2] == (0., 0.)
    for d, hi in [([1, 1], 1), ([np.nan], 1), ([0], .2)]:
        with pytest.raises(ValueError):
            positive_sum([[1]], [1], [[1]], d, 0, hi, .1)
