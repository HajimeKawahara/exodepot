import numpy as np
import pytest

from rays import surface_rays


def test_solid_angle_and_flux():
    # Integrate over the visible cap of a unit sphere, with azimuth integrated out.
    x, w = np.polynomial.legendre.leggauss(96)
    for a in (1.05, 1.5, 8.0):
        z = 1 - (1 - 1 / a) * (1 - x) / 2
        p = np.column_stack((np.sqrt(1 - z**2), x * 0, z))
        area = np.pi * (1 - 1 / a) * w
        r = surface_rays(p, p, area, p * 0, [0, 0, a], [0, 0, -1], np.zeros(3))
        exact = 2 * np.pi * (1 - np.sqrt(1 - a**-2))
        np.testing.assert_allclose(r.solid_angle.sum(), exact, rtol=1e-11)
        np.testing.assert_allclose(r.projected.sum(), np.pi / a**2, rtol=1e-11)


def test_visibility_and_velocity():
    p = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0]])
    args = p, p, np.ones(3), 2 * p, [0, 0, 3]
    front = surface_rays(*args, [0, 0, -1], [0, 0, 5])
    np.testing.assert_array_equal(front.mu, [1, 0, 0])
    np.testing.assert_array_equal(front.projected, [0.25, 0, 0])
    assert front.redshift[0] == 3
    back = surface_rays(*args, [0, 0, 1], [0, 0, -5])
    np.testing.assert_array_equal(back.projected, np.zeros(3))
    np.testing.assert_array_equal(front.solid_angle, back.solid_angle)
    assert back.redshift[0] == -7


def test_rigid_comotion():
    p = np.eye(3)
    omega = [2, 1, -3]
    r = np.array([2, 2, 1])
    v = np.cross(omega, p) + 7
    u = np.cross(omega, r) + 7
    rays = surface_rays(p, p, np.ones(3), v, r, -r / 3, u)
    np.testing.assert_allclose(rays.redshift, 0, atol=1e-14)


def test_invalid_geometry():
    p = np.eye(3)
    args = [p, p, np.ones(3), p, [0, 0, 3], [0, 0, -1], np.zeros(3)]
    for k, value in [(0, p[0]), (1, p * 2), (2, -np.ones(3)), (3, p * np.nan),
                     (4, p[0]), (5, np.zeros(3)), (6, [0])]:
        with pytest.raises(ValueError):
            surface_rays(*args[:k], value, *args[k + 1:])
