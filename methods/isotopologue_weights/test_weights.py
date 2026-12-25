from itertools import product
import numpy as np
import pytest
from weights import partition


def test_counted_molecules():
    # 72:8 becomes 72:24 rescaled to 60:20. The other 20 are unchanged.
    f = np.array([.72, .08])
    cross = np.array([[7., 1., 9.], [1., 2., 3.]])
    for mask in product([False, True], repeat=2):
        x, w = partition(f, [1., 3.], mask)
        np.testing.assert_allclose(x, [.60, .20], atol=1.e-14, rtol=0.)
        raw = cross * np.where(mask, f, 1.)[:, None]
        np.testing.assert_allclose(100. * w @ raw, 60 * cross[0] + 20 * cross[1],
                                   atol=1.e-12, rtol=0.)


def test_multispecies():
    f = np.array([[.7, .1, .2], [.36, .04, .1]])
    mask = np.array([[False, True, True], [False, False, True]])
    r = np.array([[1., 2., 0.], [1., 2., 0.]])
    a = partition(f, r, mask)
    b = partition(f, r * np.array([[1.e305], [1.e-140]]), mask)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a.fractions.sum(-1), [1., .5])
    np.testing.assert_allclose(a.fractions[:, 1] / a.fractions[:, 0], [2./7, 2./9])
    np.testing.assert_equal(a.weights[:, 2], 0.)
    nominal = partition(f, np.ones_like(f), mask)
    np.testing.assert_allclose(nominal.weights, np.where(mask, 1., f))


@pytest.mark.parametrize("f,r,m", [
    ([0., .1], [1., 1.], [False, False]),
    ([.8, .3], [1., 2.], [False, False]),
    ([.7, .1], [0., 0.], [False, False]),
    ([.7, .1], [-1., 2.], [False, False]),
    ([.7, .1], [np.nan, 2.], [False, False]),
    ([.7, .1], [1., 2.], [1, 0]),
    ([.7, .1], [1.], [True, False]),
])
def test_invalid(f, r, m):
    with pytest.raises(ValueError):
        partition(f, r, m)
