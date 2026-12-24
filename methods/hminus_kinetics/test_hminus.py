import numpy as np
import pytest

from hminus import C, H, K, hminus_balance

NU = np.array([2e14, 3e14, 6e14])
WIDTH = np.array([1e12, 2e12, 1e12])
SIGMA = np.array([1e-18, 3e-18, 4e-18])
T = 4500.0


def test_cavity():
    n = 1 / np.expm1(H * NU / (K * T))
    b = hminus_balance(NU, WIDTH, SIGMA, n, T, 1e6)
    np.testing.assert_allclose(b.departure, 1.0, rtol=2e-15)
    planck = (2 * H * NU**3 / C**2) * n
    np.testing.assert_allclose(b.emissivity_hz / b.extinction_cm1, planck, rtol=2e-15)
    np.testing.assert_allclose(
        b.detachment_s, b.spontaneous_s + b.stimulated_s, rtol=2e-15
    )


def test_driven_balance_and_signed_opacity():
    n = np.array([0.0, 0.0, 10.0])
    a = hminus_balance(NU, WIDTH, SIGMA, n, T, 1e6)
    assert a.extinction_cm1[0] < 0
    loss = 1e9
    b = hminus_balance(NU, WIDTH, SIGMA, n, T, 1e6, loss)
    assert a.departure < b.departure < 1
    np.testing.assert_allclose(
        (b.detachment_s + loss) * b.density_cm3,
        (b.spontaneous_s + b.stimulated_s + loss) * 1e6,
    )
    work = (
        4
        * np.pi
        * WIDTH
        @ (b.extinction_cm1 * (2 * H * NU**3 / C**2) * n - b.emissivity_hz)
    )
    np.testing.assert_allclose(b.radiative_heating, work)


def test_dark_without_collisions_has_no_steady_state():
    with pytest.raises(ValueError):
        hminus_balance(NU, WIDTH, SIGMA, NU * 0, T, 1e6)
