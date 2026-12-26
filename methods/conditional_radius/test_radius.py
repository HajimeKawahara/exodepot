import numpy as np
import pytest
from scipy.stats import norm

from methods.conditional_radius.radius import check


def test_rectangle():
    # In the plane the disk in one perpendicular dimension is an interval.
    x, r = 0.8, 1.25
    a = np.array([-1.5, 0.5, 2.0])
    b = np.array([0., -2.5, 1.0])
    w = np.array([0.5, 0.3, 0.2])
    u = w @ norm.cdf(x - a)
    weights = w * norm.pdf(x - a)
    v = weights @ (norm.cdf(r - b) - norm.cdf(-r - b)) / weights.sum()
    s, t = [2 * min(c, 1 - c) for c in (u, v)]
    result = check(x, r*r, 1, a, b*b, np.log(w))
    np.testing.assert_allclose(result, [u, v, s, t, s*t*(1-np.log(s*t))],
                               rtol=1e-13, atol=0.)
    # Zero weight contributes nothing. The scale of the weights is arbitrary.
    again = check(x, r*r, 1, np.r_[a, 3], np.r_[b*b, 4], np.r_[np.log(w)+99, -np.inf])
    np.testing.assert_allclose(again, result, rtol=1e-13, atol=0.)


def test_upper_tails():
    r = check(10., 96., 2, [0.], [0.], [0.])
    np.testing.assert_allclose([r.axis_p, r.radius_p], [2*norm.sf(10), 2*np.exp(-48)],
                               rtol=1e-13, atol=0.)
    assert r.combined_p > 0
    assert check(0., 0., 2, [0.], [1.], [0.]).combined_p == 0


def test_conditioning():
    # Same mixture, different observed sign along the axis.
    args = (1., 3, [-3., 3.], [0., 36.], [0., 0.])
    assert check(-3., *args).radius_cdf > 0.19
    assert check(3., *args).radius_cdf < 0.00001


def test_domain():
    for args in ((0, 1, 0, [0], [0], [0]), (0, -1, 1, [0], [1], [0]),
                 (0, 1, 1, [0], [-1], [0]), (0, 1, 1, [0], [0], [-np.inf]),
                 (0, 1, 1, [0, 1], [0], [0]), (np.nan, 1, 1, [0], [0], [0])):
        with pytest.raises(ValueError):
            check(*args)


def test_large_dimension():
    # Independent Poisson expansion using central chi squares.
    from scipy.special import gammainc
    q, n = 3090., 3019
    for shift in (0.04, 30., 100.):
        mass = np.exp(-shift/2)
        cdf = 0.
        for k in range(180):
            cdf += mass * gammainc(n/2 + k, q/2)
            mass *= shift/(2*(k+1))
        r = check(0., q, n, [0.], [shift], [0.])
        np.testing.assert_allclose(r.radius_cdf, cdf, rtol=1e-12, atol=0.)
