"""Projected moments and direct kinematic references on a unit sphere."""
import numpy as np
import pytest

from methods.disk_doppler.orbit import disk_velocity

X, Y, Z = np.eye(3)


def test_quadrature_sign():
    for sign in (-1, 1):
        d, v = disk_velocity(X, sign * Y, Z)
        # Mean x on the projected unit half disk is 4/(3*pi).
        np.testing.assert_allclose(d.weight.sum(), .5, atol=1e-14)
        np.testing.assert_allclose(d.weight @ v, -sign * 2 / (3 * np.pi), atol=1e-14)
        np.testing.assert_allclose(v, -sign * d.normal[:, 0], atol=1e-14)


def test_solid_rotation():
    d, v = disk_velocity(X, X, Z)
    np.testing.assert_allclose([d.weight @ v, d.weight @ (v*v)], [0, .25], atol=1e-14)
    for angle in (.3, 1.1, 2.6):
        s = np.cos(angle)*X + np.sin(angle)*Y
        np.testing.assert_allclose(disk_velocity(s, X, X)[1], 0.)
    e, u = disk_velocity(Y, -Y, Z)
    assert len(e.weight) == len(u) == 0


def test_oblique_projection():
    rng = np.random.default_rng(71)
    for _ in range(20):
        s, z, pole = rng.normal(size=(3, 3))
        s, z, pole = (v / np.linalg.norm(v) for v in (s, z, pole))
        d, v = disk_velocity(s*2e-28, z*1e46, pole*4)
        np.testing.assert_allclose(d.normal @ s, d.mu_in, atol=1e-14)
        np.testing.assert_allclose(d.normal @ z, d.mu_out, atol=1e-14)
        np.testing.assert_allclose(v, -np.cross(pole, d.normal) @ z, atol=1e-14)
        np.testing.assert_allclose(d.weight.sum(), (1 + z @ s)/2, atol=1e-14)
        np.testing.assert_allclose(disk_velocity(s, z, -pole)[1], -v, atol=1e-14)


def test_invalid_directions():
    for bad in (0, [0, 0], 0*Y, [0, np.inf, 0], [1, np.nan, 1], [1j, 3, 5]):
        with pytest.raises(ValueError):
            disk_velocity(X, bad, Y)

def test_nearly_full_oblique():
    v = np.array([.513, -.238, .2])
    for scale in (0, 1e-15, 1e-10):
        d, _ = disk_velocity(v + scale*Z, v, Y)
        np.testing.assert_allclose(d.normal @ (v/np.linalg.norm(v)), d.mu_out, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(d.normal, axis=1), 1., atol=1e-14)
