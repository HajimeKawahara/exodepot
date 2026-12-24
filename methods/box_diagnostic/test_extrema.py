import numpy as np
import pytest

from extrema import minimum


def test_analytic_ellipsoids():
    rng = np.random.default_rng(15)
    for _ in range(12):
        q, _ = np.linalg.qr(rng.normal(size=(12, 5)))
        A = q * np.linspace(.6, 2., 5)
        y = rng.normal(size=12)
        c = rng.normal(size=5)
        x = np.linalg.lstsq(A, y, rcond=None)[0]
        budget = np.sum((y-A@x)**2)+.4
        truth = c@x - np.sqrt(.4*c@np.linalg.solve(A.T@A, c))
        low, high, v = minimum(A, y, c, x-2., x+2., budget)
        assert low <= truth+1.e-11 and truth <= high+1.e-11
        assert high-low < 2.e-5 and np.sum((y-A@v)**2) <= budget+1.e-12


def test_active_bound_and_null_direction():
    # A single measurement restricts the sum to [1.4, 1.6].
    A = np.array([[1., 1., 0.]])
    lo, hi, v = minimum(A, [1.5], [2., 1., -1.], 0., 1., .01)
    assert lo <= .8+1.e-12 <= hi+1.e-11
    np.testing.assert_allclose(v, [.4, 1., 1.], atol=1.e-8)
    a, b, _ = minimum(A, [1.5], [2., 1., -1.], 0., 1., 4.)
    assert a == b == -1.


def test_infeasible_and_invalid():
    for t, hi in [(.1, 1.), (5., 0.), (np.nan, 1.)]:
        with pytest.raises(ValueError):
            minimum([[1.]], [2.], [1.], 0., hi, t)
