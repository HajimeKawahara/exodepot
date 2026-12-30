import numpy as np
import pytest

from cone import cone_quadrature, ring_fraction


def test_exact_rings():
    m = np.array([-1.0, -0.8, 0.0, 0.8, 1.0])
    np.testing.assert_equal(ring_fraction(m, 1.0, 0.0), [0, 0, 0, 1, 1])
    np.testing.assert_equal(ring_fraction(m, 1.0, np.pi), [1, 1, 0, 0, 0])
    assert ring_fraction(1.0, 0.4, 0.4) == 0.5
    assert ring_fraction(-1.0, np.pi - 0.4, 0.4) == 0.5


def test_azimuth_sweep():
    phi = np.pi * (np.arange(40000) + 0.5) / 40000
    m = np.linspace(-0.95, 0.95, 41)
    for r, s in [(0.3, 0.7), (0.8, 0.1), (1.7, 2.1)]:
        d = m[:, None] * np.cos(s) + np.sqrt(1 - m[:, None] ** 2) * np.sin(s) * np.cos(phi)
        np.testing.assert_allclose(ring_fraction(m, r, s), (d > np.cos(r)).mean(1), atol=2e-5)


@pytest.mark.parametrize("radius, separation", [
    (0.2, 0.), (0.3, 0.16), (0.5, 0.5), (0.16, 1.2),
    (0.4, 0.401), (0.4, 0.3999), (1e-6, 2e-6),
])
def test_moments(radius, separation):
    mu, w = cone_quadrature(radius, separation, 32)
    assert np.all(w > 0) and np.all((mu > 0) & (mu < 1))
    z, t = np.cos(radius), np.cos(separation)
    q = (1 + z + z * z) / 3
    np.testing.assert_allclose([w.sum(), w @ mu, w @ mu**2],
                               [1, t * (1 + z) / 2, t*t*q + (1-t*t)*(1-q)/2], atol=2e-12, rtol=0)


def test_domain():
    for args in [(0., 0.1), (0.5, 1.3), (0.5, -0.2), (0.2, 0.2, 1)]:
        with pytest.raises(ValueError):
            cone_quadrature(*args)
    with pytest.raises(ValueError):
        ring_fraction(1.3, 0.1, 0.)
