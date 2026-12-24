import numpy as np
import pytest
from integral import area_support, log_envelope


def test_log_with_unknown_continuum_and_both_signs():
    rng = np.random.default_rng(301)
    b = rng.uniform(0, 0.12, (24, 12))
    w = rng.normal(size=b.shape)
    w -= ((w * b).sum(1) / (b * b).sum(1))[:, None] * b
    for cap in (None, 1.6):
        bias, up, down = log_envelope(w, b, 1.0, cap)
        c = np.linspace(0, 1, 300)[:, None, None]
        y = (w * np.log1p(b * c)).sum(-1)
        assert np.all(y <= bias + 1e-13)
        flux = rng.uniform(0, cap or 30, y.shape + (12,))
        e, a = np.maximum(flux - c, 0), np.maximum(c - flux, 0)
        test = (w * np.log1p(b * flux)).sum(-1)
        assert np.all(test <= bias + (up * e + down * a).sum(-1) + 1e-13)


def test_native_operator_and_rectangle_limit():
    m = np.array([[0.75, 0.25, 0], [0, 0.5, 0.5]])
    w = np.array([4.0, -1.0])
    b = np.array([0.1, 0.4])
    bias, up, _ = log_envelope(w, b, 0.1, 1.0)
    support = area_support(up @ m, 0.2)
    for a in np.eye(3) * 0.8:
        value = w @ np.log1p(b * (0.1 + m @ a))
        assert value <= bias + support * 0.2 * a.sum()
    np.testing.assert_allclose(support, 1.5)
    assert area_support([-1, -2], 1.0) == 0


def test_continuous_centers_and_broader_lines():
    x = np.arange(40) * 0.25
    r = np.stack([np.sin(x), np.cos(x), x - 3])
    upper = area_support(r, 0.25, 0.85)
    centers = np.linspace(-5, 15, 4001)
    for sigma in (0.85, 0.87, 1.5, 3):
        u = (x[:, None] - centers) / sigma
        values = r @ np.exp(-u**2 / 2) / (np.sqrt(2 * np.pi) * sigma)
        assert np.all(values.max(-1) <= upper + 1e-12)
    np.testing.assert_allclose(area_support([1], 0.1, 2), 1 / np.sqrt(8 * np.pi))


def test_reject_bad_domains():
    for args in [([], 1), ([1], -1), ([1], 1, -1), ([np.inf], 1)]:
        with pytest.raises(ValueError):
            area_support(*args)
    for args in [([1], -1, 0), ([1], 1, -2), ([1], 1, 1, 0), ([1j], 1, 1)]:
        with pytest.raises(ValueError):
            log_envelope(*args)
