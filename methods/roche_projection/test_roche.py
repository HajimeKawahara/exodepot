import numpy as np
import pytest

from roche import project_roche


def test_spherical_disk_and_velocity_sign():
    x = np.linspace(-1.1, 1.1, 45)[:, None]
    y = np.linspace(-1.1, 1.1, 47)
    r2 = x * x + y * y
    p = project_roche(x, y, [0, 1, 0], 0)
    visible = r2 <= 1
    np.testing.assert_array_equal(p.visible, visible)
    np.testing.assert_allclose(p.z, np.sqrt(np.maximum(0, 1 - r2)), atol=2e-12)
    np.testing.assert_allclose(p.mu, p.z, atol=2e-12)
    np.testing.assert_allclose(p.gravity, visible, atol=2e-12)
    np.testing.assert_allclose(p.redshift, np.where(visible, x, 0))


def test_pole_equator_and_silhouette():
    for w in (0.15, 0.4):
        r = 1 / (1 + 0.5 * w)
        pole = project_roche(0, 0, [0, 0, 1], w)
        equator = project_roche(0, 0, [0, 1, 0], w)
        np.testing.assert_allclose([pole.z, pole.gravity, pole.mu], [r, r**-2, 1])
        np.testing.assert_allclose([equator.z, equator.gravity], [1, 1 - w])
        edge = project_roche(0, [r - 1e-6, r + 1e-6], [0, 1, 0], w)
        np.testing.assert_array_equal(edge.visible, [True, False])


def test_tilted_star():
    w = 0.22
    axis = np.array([-0.6, 0, 0.8])
    x, y = np.random.default_rng(8).uniform(-1, 1, (2, 4096))
    p = project_roche(x, y, axis, w)
    j = p.visible
    xyz = np.stack((x[j], y[j], p.z[j]))
    d = axis @ xyz
    r = np.linalg.norm(xyz, axis=0)
    np.testing.assert_allclose(
        1 / r + w * (r * r - d * d) / 2, 1 + w / 2, rtol=0, atol=1e-12
    )
    assert np.all(p.mu[j] > 0)
    assert np.any(p.z[j] < 0)
    reverse = project_roche(x, y, -axis, w)
    np.testing.assert_array_equal(reverse.gravity, p.gravity)
    np.testing.assert_allclose(reverse.redshift, -p.redshift)


def test_domain():
    for axis, w in [([0, 0, 0], 0.2), ([0, 1, 0], 0.9)]:
        with pytest.raises(ValueError):
            project_roche(0, 0, axis, w)
