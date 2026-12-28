import numpy as np
import pytest

from methods.normal_stress.bound import stress_floor


def test_known_fluxes_and_exchange_of_sides():
    # A root beyond the cap, increasing imbalance, interior root, equal
    # pressures, then equal densities at different pressures.
    p = np.array([[2, 2, 1.25, 2, 3], [1, 1, 1, 2, 1]])
    rho = np.array([[2, 1, 2, 2, 1], [1, 2, 1, 1, 1]])
    for sides in ([0, 1], [1, 0]):
        gap, excluded = stress_floor(p[sides], rho[sides])
        np.testing.assert_allclose(gap, [1 / 6, 1, 0, 0, 2], atol=1e-14, rtol=0)
        np.testing.assert_array_equal(excluded, [False, True, False, False, True])


def test_includes_sonic_endpoint():
    gap, excluded = stress_floor([2, 1], [2, 1], gamma=2)
    assert gap == 0 and not excluded


def test_invalid_states():
    with pytest.raises(ValueError):
        stress_floor([2, 1], [0, 1])
    with pytest.raises(ValueError):
        stress_floor([1], [1])
    with pytest.raises(ValueError):
        stress_floor([1, 2], [1, 2], gamma=np.nan)
