import numpy as np
import pytest

from maxwell import rate_coefficient

MASS = 9.10938e-31


def test_constant_cross_section_and_threshold():
    t = np.array([1000.0, 5000.0, 1.0e5])
    theta = t * 1.380649e-23 / 1.602176634e-19
    e = np.array([0.2, 0.21, 1.0, 10.0])
    a, b = e[0] / theta, e[-1] / theta
    band = (a + 1) * np.exp(-a) - (b + 1) * np.exp(-b)
    speed = 100 * np.sqrt(8 * 1.380649e-23 * t / (np.pi * MASS))
    actual = rate_coefficient(e, np.full_like(e, 1e-16), t, MASS)
    np.testing.assert_allclose(actual, 1e-16 * speed * band, rtol=2e-13)


def test_small_intervals_and_mass():
    t = 1.602176634e-19 / 1.380649e-23
    delta = 1e-11
    k = rate_coefficient([0, delta], [0, 1], t, MASS)
    expected = 100 * np.sqrt(8 * 1.602176634e-19 / (np.pi * MASS)) * delta**2 / 2
    np.testing.assert_allclose(k, expected, rtol=1e-10)
    np.testing.assert_allclose(rate_coefficient([0, delta], [0, 1], t, 4 * MASS), k / 2)


@pytest.mark.parametrize(
    "e,s,t", [([0, 0], [1, 2], 300), ([1, 2], [-1, 2], 300), ([1, 2], [1, 2], 0)]
)
def test_invalid_inputs(e, s, t):
    with pytest.raises(ValueError):
        rate_coefficient(e, s, t, MASS)
