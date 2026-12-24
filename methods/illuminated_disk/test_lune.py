import numpy as np
import pytest

from lune import illuminated_disk


def test_area_and_lambert_phase():
    for a in np.linspace(0, np.pi, 31):
        d = illuminated_disk(a)
        np.testing.assert_allclose(d.weight.sum(), (1 + np.cos(a)) / 2, atol=2e-14)
        expected = 2 / (3 * np.pi) * (np.sin(a) + (np.pi - a) * np.cos(a))
        np.testing.assert_allclose(d.weight @ d.mu_in, expected, atol=2e-14)


def test_geometry():
    for a in (0.0, 0.4, 1.2, np.pi / 2, 2.9):
        d = illuminated_disk(a, 13)
        s = [np.sin(a), 0.0, np.cos(a)]
        np.testing.assert_allclose(np.linalg.norm(d.normal, axis=1), 1.0)
        np.testing.assert_allclose(d.normal @ s, d.mu_in, atol=1e-14)
        np.testing.assert_allclose(d.normal[:, 2], d.mu_out)
        i, o = d.mu_in, d.mu_out
        dot = i * o + np.sqrt((1 - i**2) * (1 - o**2)) * np.cos(d.relative_azimuth)
        np.testing.assert_allclose(dot, np.cos(a), atol=2e-14)
        assert np.all((d.weight > 0) & (i > 0) & (o > 0))


def test_thin_crescent():
    a = np.nextafter(np.pi, 0.0)
    d = illuminated_disk(a)
    np.testing.assert_allclose(d.weight.sum(), (np.pi - a)**2 / 4, rtol=1e-12, atol=0)
    assert d.mu_in.min() > 0 and d.mu_out.min() > 0
    assert illuminated_disk(np.pi).normal.shape == (0, 3)


def test_inputs():
    for a in (-0.1, np.inf, np.nan, 3.2, [1.0], '2', 1j):
        with pytest.raises(ValueError):
            illuminated_disk(a)
    for n in (0, -1, 3.5, True):
        with pytest.raises(ValueError):
            illuminated_disk(1.0, n)
