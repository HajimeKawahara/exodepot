import numpy as np
import pytest

from methods.reduced_excitation.rates import excitation


@pytest.mark.parametrize("slope,gap", [(0.0, 37000.0), (0.6, 2700.0), (-0.3, 0.0)])
def test_power_law_strength(slope, gap):
    grid = np.array([1200.0, 3900.0, 9700.0])
    t = np.array([[1200.0, 1500.0, 2200.0], [3900.0, 5600.0, 9700.0]])

    def analytic(x):
        return 1.7e-6 * (x / 2500) ** slope / np.sqrt(x) * np.exp(-gap / x)

    actual = excitation(t, grid, analytic(grid), gap)
    assert actual.shape == t.shape
    np.testing.assert_allclose(actual, analytic(t), rtol=2e-13, atol=0)
    assert excitation(3150.0, grid, analytic(grid), gap) == pytest.approx(
        analytic(3150.0), rel=2e-13, abs=0
    )


def test_large_gap_knots_and_overflow():
    q = [1e-20, 1e-8]
    grid = [1500, 6000]
    np.testing.assert_allclose(excitation(grid, grid, q, 1e21), q, rtol=2e-13, atol=0)
    with pytest.raises(FloatingPointError):
        excitation(3000, grid, q, 1e21)


def test_geometric_midpoint():
    # At the geometric midpoint the reduced strength is the geometric mean.
    q = excitation(2000, [1000, 4000], [2, 8], 8000)
    assert q == pytest.approx(4 * np.exp(1.0))
    assert q != pytest.approx(4)


@pytest.mark.parametrize("t,grid,q,gap", [
    (0.99, [1, 2], [1, 2], 1),
    ([2.01], [1, 2], [1, 2], 1),
    (np.nan, [1, 2], [1, 2], 1),
    (1, [1, 1], [1, 2], 1),
    (1, [0, 2], [1, 2], 1),
    (1, [1, 2], [1, 0], 1),
    (1, [1, 2], [1, np.inf], 1),
    (1, [1, 2], [1], 1),
    (1, [1, 2], [1, 2], -1),
    (1, [1, 2], [1, 2], [1, 1]),
])
def test_refuse(t, grid, q, gap):
    with pytest.raises(ValueError):
        excitation(t, grid, q, gap)
