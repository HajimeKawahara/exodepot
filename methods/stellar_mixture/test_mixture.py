import numpy as np
import pytest

from mixture import support


def test_grey():
    d = np.outer([.5, 1.2], [1., .8, 1.4])
    n = np.array([[.5, 1.], [1.2, .6]])
    b = support([1., -1.], d, n)
    np.testing.assert_allclose([b.value, b.upper], 1.5 / .8)
    assert b.chord == 1


def test_interior():
    # The maximum of -1/(1+t) - 1/(2-t) occurs at t = 1/2.
    b = support([-1., -1.], [[1., 2.], [2., 1.]], np.ones((2, 1)))
    np.testing.assert_allclose([b.value, b.upper], -4/3, atol=1e-14, rtol=0)
    # An independent vertex-only search misses the optimum.
    assert b.upper > -1.5


@pytest.mark.parametrize("sign", [-1., 1.])
def test_simplex(sign):
    rng = np.random.default_rng(107)
    for _ in range(10):
        h = sign * rng.normal(size=8)
        d = rng.uniform(.8, 1.2, (8, 3))
        n = rng.uniform(.5, 1.4, (8, 4))
        b = support(h, d, n)
        grid = np.array([(i, j, 100-i-j) for i in range(101) for j in range(101-i)]).T / 100
        scores = ((h[:, None] * n).T @ (1 / (d @ grid)))
        assert scores.max() <= b.upper + 1e-12
        assert b.value <= b.upper and min(b.disk) >= 0
        np.testing.assert_allclose(b.disk.sum(), 1.)
        np.testing.assert_allclose(h @ (n[:, b.chord] / (d @ b.disk)), b.value, atol=1e-12)
        assert b.value >= (h @ (n[:, 0, None] / d)).max() - 1e-12


def test_limits():
    assert support([0.], [[1.]], [[0.]]).upper == 0
    with pytest.raises(ValueError, match="positive"):
        support([1.], [[0.]], [[1.]])
    with pytest.raises(ValueError, match="channel"):
        support([1.], [[1.], [1.]], [[1.]])
