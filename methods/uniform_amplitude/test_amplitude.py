import numpy as np
import pytest
from scipy.integrate import quad

from amplitude import log_average


def test_direct_integration():
    rng = np.random.default_rng(51894)
    q = 10.**rng.uniform(-15, 3, (80, 1))
    b = rng.uniform(-40., 40., 4)
    left = rng.uniform(-.5, .2, (80, 4))
    right = left + 10.**rng.uniform(-8., .2, (80, 4))
    values = log_average(b, q, left, right)
    for i, j in np.ndindex(values.shape):
        lo, hi = left[i, j], right[i, j]
        def exponent(a):
            return a * (b[j] - .5 * q[i, 0] * a)
        offset = exponent(np.clip(b[j] / q[i, 0], lo, hi))
        def density(t):
            return np.exp(exponent(lo + t * (hi - lo)) - offset)
        ref = offset + np.log(quad(density, 0., 1., epsabs=1e-13, epsrel=1e-13)[0])
        assert abs(values[i, j] - ref) < 1.e-11


def test_limits():
    assert log_average(0., 0.) == 0.
    assert abs(log_average(1., 0.) - np.log(np.expm1(1.))) < 1.e-14
    assert abs(log_average(-1.e10, 1.) + np.log(1.e10)) < 1.e-13
    assert abs(log_average(0., 1.e18, -1., 1.) - .5 * np.log(np.pi / 2.e18)) < 1.e-13
    assert abs(log_average(-.0001, 1.e-6) - log_average(.0001, 1.e-6, -1., 0.)) < 1.e-14


def test_reversal_and_units():
    b = np.array([-2., .4, 2.])
    v = log_average(b, 1.5)
    np.testing.assert_allclose(v, log_average(-b, 1.5, -1., 0.), atol=1.e-14)
    np.testing.assert_allclose(v, log_average(10.*b, 150., 0., .1), atol=1.e-14)


@pytest.mark.parametrize("args", [(0., -1.), (1., 1., 2., 2.), (0., np.nan)])
def test_invalid(args):
    with pytest.raises(ValueError):
        log_average(*args)
