import numpy as np
import pytest
from scipy.special import ndtr

from methods.paired_precision.precision import noise_limit


def test_known_power_with_zero_and_opposite_signs():
    # At sd = sqrt(2) the three noncentralities are 3, -3 and 0.
    target = (2 * (0.5 + ndtr(-6)) + 2 * ndtr(-3)) / 3
    sd = noise_limit([3, -3, 0], (0.1, 10), power=target)
    assert abs(sd - np.sqrt(2)) < 1e-12


def test_no_crossing():
    assert noise_limit([0, 0], (0.1, 10)) is None
    assert noise_limit([1], (10, 20)) is None
    assert noise_limit([10], (0.1, 1)) is None


def test_bad_settings():
    with pytest.raises(ValueError):
        noise_limit([], (0.1, 10))
    with pytest.raises(ValueError):
        noise_limit([1], (2, 1))
    with pytest.raises(ValueError):
        noise_limit([1], (1, 2), power=0.001)
