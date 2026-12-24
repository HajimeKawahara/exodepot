import numpy as np
import pytest
from scipy.integrate import quad

from coulomb import MAX_DRAG, PEAK_SPEED, drag, drift


def test_velocity_integral():
    x = np.array([0., 1e-16, 1e-5, .001, .2, .8, 2., 9.])
    integral = [2*z/np.sqrt(np.pi) * quad(
        lambda u: u*u*np.exp(-(z*u)**2), 0., 1.
    )[0] for z in x]
    np.testing.assert_allclose(drag(x), integral, rtol=2e-12)
    np.testing.assert_allclose(drag(100.), 5e-5, rtol=1e-13)


def test_weak_branch():
    x = np.geomspace(1e-160, .952, 48).reshape(8, 6)
    np.testing.assert_allclose(drift(drag(x)), x, rtol=1e-12)
    assert drift(0.) == 0.
    assert drift(drag(2.)) < PEAK_SPEED
    assert drag(drift(drag(2.))) == pytest.approx(drag(2.))


def test_turnover():
    assert .967 < PEAK_SPEED < .969
    assert .213 < MAX_DRAG < .215
    assert drift(MAX_DRAG) == PEAK_SPEED
    assert np.isnan(drift(np.nextafter(MAX_DRAG, 1.)))
    assert drag(PEAK_SPEED - 1e-5) < MAX_DRAG
    assert drag(PEAK_SPEED + 1e-5) < MAX_DRAG
    y = MAX_DRAG * (1 - np.geomspace(1e-13, .98, 101))
    np.testing.assert_allclose(drag(drift(y)), y, rtol=2e-13)


def test_domain():
    for f in (drag, drift):
        for y in (-1., np.nan, np.inf):
            with pytest.raises(ValueError):
                f([0., y])
