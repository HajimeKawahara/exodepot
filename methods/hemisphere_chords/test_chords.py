import numpy as np
import pytest
from scipy.integrate import quad

from chords import hemisphere_chords


def lengths(rule, a, c):
    p, u, w = rule
    x = np.divide(-p, u, out=np.zeros_like(p), where=u != 0).clip(a, c)
    return np.where(u == 0, (p > 0) * (c - a), np.where(u > 0, c - x, x - a))


def test_isotropic_chord_moments():
    for b, a, c in [(0.3, -2, 1.5), (0.02, 0.1, 1.7), (1.2, -0.7, -0.3)]:
        rule = hemisphere_chords([b], a, c, 48)
        d = lengths(rule, a, c)
        p, u, w = rule
        assert w.min() >= 0
        np.testing.assert_allclose(w.sum(), 1, atol=1e-14)
        np.testing.assert_allclose((w * d).sum(), (c - a) / 2, atol=1e-13, rtol=0)
        crossing = (p + u * a) * (p + u * c) < 0
        angle = np.arctan(c / b) - np.arctan(a / b)
        np.testing.assert_allclose(w[crossing].sum(), angle / np.pi, atol=2e-14, rtol=0)
        # For two points separated by angle g, P(both positive) = (pi-g)/(2*pi).
        integral = quad(
            lambda z: (2 * z - a - c) * np.arctan(z / b), a, c, epsabs=1e-13
        )[0]
        ref = (c - a) ** 2 / 2 - integral / np.pi
        np.testing.assert_allclose((w * d**2).sum(), ref, atol=2e-11, rtol=0)


@pytest.mark.parametrize("u", [0.0, 0.2, 0.9, 0.999, 1.0])
def test_ring(u):
    b = np.array([0.1, 0.5, 1.2, 3.0])
    a, c = -0.4, 1.3
    rule = hemisphere_chords(b, a, c, 24, cosine=u)
    p, mu, w = rule
    assert np.all(mu == u) and np.min(w) >= 0
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-14, rtol=0)
    d = lengths(rule, a, c)
    # Uniform independent azimuth grid, including both constant-sign regions.
    phi = (np.arange(131072) + 0.5) * (2 * np.pi / 131072)
    pos = np.cos(phi) * b[:, None] * np.sqrt(1 - u * u)
    ref = c - np.clip(-pos / u, a, c) if u else (pos > 0) * (c - a)
    np.testing.assert_allclose((w * d).sum(1), ref.mean(1), atol=3e-9, rtol=0)
    np.testing.assert_allclose((w * d**2).sum(1), (ref**2).mean(1), atol=1e-8, rtol=0)


def test_intervals_and_domain():
    b = np.array([0.1, 0.5])
    x = hemisphere_chords(b, [-1, 1], 2, 4)
    for j, lo in enumerate([-1, 1]):
        row = hemisphere_chords([b[j]], lo, 2, 4)
        for v, r in zip(x, row):
            np.testing.assert_array_equal(v[j], r[0])
    for values in [([0], 0, 1, 4), (b, 0, 0, 4), (b, np.nan, 1, 4), (b, 0, 1, 0)]:
        with pytest.raises(ValueError):
            hemisphere_chords(*values)
    with pytest.raises(ValueError):
        hemisphere_chords(b, -1, 1, cosine=-0.1)


def test_crossing_only_partition():
    # For a ring use the difference of two analytic azimuth fractions.
    b = np.array([0.02, 0.5, 0.4, 1.0])
    a = np.array([-2.0, -0.4, 0.7, -3.0])
    c = np.array([-0.25, 0.4, 0.9, 1.0])
    for u in (0.3, 0.7, 0.99999):
        p, mu, w = hemisphere_chords(b, a, c, 6, cosine=u)
        change = (p + mu * a[:, None]) * (p + mu * c[:, None]) < 0
        x = np.arcsin(np.clip(u * np.stack([a, c]) / (b * np.sqrt(1 - u * u)), -1, 1))
        np.testing.assert_allclose(
            (w * change).sum(1), (x[1] - x[0]) / np.pi, atol=1e-14, rtol=0
        )


def test_near_axis_projections():
    b = np.array([0.01, 1.0, 1.2])
    p, u, w = hemisphere_chords(b, -0.001, 0.001, 8)
    assert np.all(abs(p) <= b[:, None] * np.sqrt(1 - u * u))
