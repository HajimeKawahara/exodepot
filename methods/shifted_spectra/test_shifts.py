import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from shifts import peak_response, shifted_spectra


def test_against_direct_evaluation():
    rng = np.random.default_rng(5)
    x = np.sort(rng.uniform(-12, 12, 40))
    y = rng.normal(size=(2, 3, x.size))
    p = np.array([1.4, -3.9, 0.0, 0.49])
    model = shifted_spectra(x, y, p, [-3, 2])
    weights = rng.normal(size=(2, 3, p.size))
    spline = CubicSpline(x, y, axis=-1)
    shifts = np.linspace(-3, 2, 3001)
    direct = np.moveaxis(spline(p - shifts[:, None]), -2, 0)
    np.testing.assert_allclose(model(shifts), direct, atol=1e-10)
    top, shift = peak_response(model, weights)
    assert top >= (direct * weights).sum(axis=(1, 2, 3)).max() - 1e-10
    np.testing.assert_allclose(top, (spline(p - shift) * weights).sum(), atol=1e-10)


def test_interior_and_endpoints():
    x = np.arange(-8, 9)
    model = shifted_spectra(x, x**2, [1.1], [-3, 3])
    np.testing.assert_allclose(peak_response(model, [-1]), [0, 1.1], atol=1e-13)
    np.testing.assert_allclose(peak_response(model, [1]), [4.1**2, -3])
    assert np.isnan(model(3.1)).all()


def test_flat_and_linear():
    model = shifted_spectra([-2, 2], [0, 4], [0, 1], [-1, 1])
    np.testing.assert_allclose(peak_response(model, [1, -1])[0], -1)
    np.testing.assert_allclose(peak_response(model, [-1, 0]), [-1, 1])
    assert peak_response(model, [0, 0])[0] == 0


def test_domain():
    with pytest.raises(ValueError):
        shifted_spectra([0, 2], [1, 3], [1], [-1.1, 1])
    model = shifted_spectra([0, 2], [1, 3], [1], [-1, 1])
    for w in [[np.nan], [1, 2]]:
        with pytest.raises(ValueError):
            peak_response(model, w)
