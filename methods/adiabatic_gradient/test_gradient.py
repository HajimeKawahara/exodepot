import numpy as np
import pytest

from gradient import gradient


def test_dry_gas():
    result = gradient([200., 300.], [[1e4], [3e5]], lambda t, p: (1000 * t, 287 * t/p))
    assert result.cp.shape == (2, 2)
    np.testing.assert_allclose(result.adiabatic, 0.287, rtol=3e-9)
    np.testing.assert_allclose(result.from_volume, 0.287, rtol=3e-9)
    np.testing.assert_allclose(result.cp, 1000, rtol=3e-9)


def test_thermal_expansion():
    # v = 2T/P + b + aT^2 gives entropy = 7 log T - 2 log P - 2aTP + const.
    a, b = 0.01, 0.25
    t, p = np.array([2., 3., 4.]), np.array([6., 4., 2.])

    def pair(t, p):
        return 7*t + p*(b - a*t**2), 2*t/p + b + a*t**2

    expected = (2 + 2*a*t*p)/(7 - 2*a*t*p)
    coarse, fine = [gradient(t, p, pair, step=s) for s in (0.02, 0.005)]
    for c, f in zip(coarse[:2], fine[:2]):
        np.testing.assert_allclose(f, expected, rtol=6e-6)
        assert np.max(abs(f-expected)) < np.max(abs(c-expected))/15


def test_inconsistent_enthalpy():
    out = gradient(2., 5., lambda t, p: (7*t + p, 2*t/p))
    assert abs(out.from_volume - out.adiabatic) > 0.3


def test_invalid():
    for state in [lambda t, p: (t, -p), lambda t, p: (t*0, p),
                  lambda t, p: (t, 1.), lambda t, p: (t*np.inf, p)]:
        with pytest.raises(ValueError):
            gradient([2.], 1., state)
    for t, p, step in [(0., 1., 0.1), (2., np.nan, 0.1), (1., 1., 0.)]:
        with pytest.raises(ValueError):
            gradient(t, p, lambda t, p: (2*t, t/p), step)
