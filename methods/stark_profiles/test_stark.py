import numpy as np
import pytest

from stark import stark_profile

V = np.linspace(-10.0, 10.0, 401)
X = np.linspace(0.0, 12.0, 31)
G = np.exp(-(X**2) / 2)
T = [2e3, 8e3]
N = [1e10, 1e14]


def test_thermal_width_only_once():
    table = np.tile(G, (2, 2, 1))
    result = stark_profile(V, 4000.0, 1e12, 1.0, T, N, X, table, extra_sigma=0.75)
    expected = np.exp(-0.5 * (V / 1.25) ** 2)
    np.testing.assert_allclose(result, expected / (0.05 * expected.sum()), atol=1e-14)


def test_log_grid_midpoint_and_wings():
    table = np.array([[G, G + 0.1 / (1 + X**2)], [3 * G, G + 0.5 / (1 + X**2)]])

    def profile(t, n, s=0.0):
        return stark_profile(V, t, n, 1.0, T, N, X, table, s)

    result = profile(4000.0, 1e12)
    np.testing.assert_allclose(result, sum(profile(t, n) for t in T for n in N) / 4)
    broadened = profile(4000.0, 1e12, 0.8)
    np.testing.assert_allclose(0.05 * broadened.sum(), 1.0, atol=1.0e-13)
    np.testing.assert_allclose(broadened, broadened[::-1], atol=1e-14)
    assert broadened.min() > 0 and broadened.max() < result.max()


@pytest.mark.parametrize(
    "t,n,width", [(1000.0, 1e11, 1.0), (4000.0, 1e16, 1.0), (4000.0, 1e11, 0.5)]
)
def test_outside_grid(t, n, width):
    with pytest.raises(ValueError):
        stark_profile(V, t, n, width, T, N, X, np.tile(G, (2, 2, 1)))
