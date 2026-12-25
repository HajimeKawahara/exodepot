import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erf, log_ndtr, ndtr
from scipy.stats import norm

from rectangle import log_mass


def test_independent_extreme_tails_and_batch():
    mu = np.array([[0, 0], [0.3, 44], [0.3, -44], [43, 0.4]])
    left = -1 - np.abs(mu)
    right = 1 - np.abs(mu)
    ref = np.sum(log_ndtr(right) + np.log1p(-np.exp(log_ndtr(left) - log_ndtr(right))), 1)
    for axis in (0, 1):
        v = log_mass(mu.reshape(2, 2, 2), np.eye(2), [-1, -1], [1, 1], axis=axis)
        assert v.shape == (2, 2)
        np.testing.assert_allclose(v.ravel(), ref, rtol=0, atol=3e-11)


@pytest.mark.parametrize("width", [1e-3, 1e-12, 1e-18])
def test_thin_box(width):
    # The centered probability factors even when the two CDFs round alike.
    ref = np.log(erf(1 / np.sqrt(2))) + np.log(erf(width / np.sqrt(8)))
    for axis in (0, 1):
        value = log_mass([0, 0], np.eye(2), [-1, -width/2], [1, width/2], axis=axis)
        np.testing.assert_allclose(value, ref, rtol=0, atol=2e-14)


def test_thin_correlated_tail():
    # For means (.6 mu, mu), X given Y=y has mean .6 y and sd .8.
    # Factor out the Y density at zero to avoid underflow at mu=40.
    mu = np.array([0., 40., -40.])
    means = np.column_stack((.6 * mu, mu))

    def integrand(y, m):
        return np.exp(y * (m - y/2)) * (ndtr(1 - .75*y) - ndtr(-1 - .75*y))

    for w in (.01, 1e-4, 1e-18):
        scaled = [quad(integrand, -w/2, w/2, args=(m,), epsabs=0, epsrel=1e-12)[0] for m in mu]
        ref = np.log(scaled) - (np.log(2*np.pi) + mu**2) / 2
        for axis in (0, 1):
            v = log_mass(means, [[1, .6], [.6, 1]], [-.8, -w/2], [.8, w/2], axis=axis)
            np.testing.assert_allclose(v, ref, rtol=0, atol=2e-12)


@pytest.mark.parametrize("rho", [-0.91, 0.0, 0.85])
def test_quadrant(rho):
    # Truncating two standard normal tails above 10 loses less than 2e-23.
    value = log_mass([0, 0], [[1, rho], [rho, 1]], [0, 0], [10, 10])
    np.testing.assert_allclose(np.exp(value), 0.25 + np.arcsin(rho) / (2*np.pi), atol=2e-13, rtol=0)


def test_correlated_shifted_box():
    mean = [1, -2]
    cov = [[4, -1.5], [-1.5, 1]]
    a, b = [-3, -3.2], [2, 1]

    def integrand(y):
        conditional = norm(1 - 1.5*(y + 2), np.sqrt(4 - 1.5**2))
        return norm.pdf(y + 2) * (conditional.cdf(b[0]) - conditional.cdf(a[0]))

    p = quad(integrand, a[1], b[1], epsabs=1e-13, epsrel=1e-13)[0]
    for axis in (0, 1):
        for order in (48, 96):
            value = log_mass(mean, cov, a, b, axis=axis, order=order)
            np.testing.assert_allclose(value, np.log(p), rtol=0, atol=2e-13)


def test_domain():
    args = ([0, 0], np.eye(2), [-1, -1], [1, 1])
    for changes in ({0: [0]}, {0: [0, np.nan]}, {1: np.ones((2, 2))},
                    {1: [[1, 0], [1, 1]]}, {2: [0, 2]}, {3: [1, np.inf]}):
        with pytest.raises(ValueError):
            log_mass(*(changes.get(i, x) for i, x in enumerate(args)))
    for kw in ({"axis": 2}, {"order": 1}, {"order": 1.5}):
        with pytest.raises(ValueError):
            log_mass(*args, **kw)
