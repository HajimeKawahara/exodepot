import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from methods.nodal_projection.nodal import project


def test_rotation_and_frame():
    spin = np.array([2., -2., 1.]) / 3
    pole = np.array([0., 0.8, 0.6])
    angle = np.linspace(-7, 7, 103).reshape(103, 1)
    q = project(spin, pole, 6., angle)
    expected = Rotation.from_rotvec(angle * spin).apply(pole)
    np.testing.assert_allclose(q.pole[:, 0], expected, rtol=0, atol=2e-15)
    np.testing.assert_allclose(q.pole @ spin, spin @ pole, rtol=0, atol=1e-15)
    np.testing.assert_allclose(q.impact[:, 0], 6 * expected[:, 2], rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(q.frame), 1., rtol=0, atol=8e-16)
    vec = np.stack([np.sin(q.obliquity), np.cos(q.obliquity)], axis=-1)
    fixed = (q.frame @ vec[..., None])[..., 0]
    np.testing.assert_allclose(fixed, np.broadcast_to(spin[:2] / np.linalg.norm(spin[:2]), fixed.shape),
                               rtol=0, atol=9e-16)


def test_impact_sign_and_shadow():
    q = project([-1., 0., 0.], [0., 1., 0.], 4., -0.125)
    np.testing.assert_allclose(q.impact, 4 * np.sin(0.125))
    np.testing.assert_allclose(q.frame, np.eye(2))
    assert q.obliquity == -np.pi / 2
    # At conjunction the sky coordinate is (0, -b). A spin to the left
    # makes the patch move toward the observer, hence a negative redshift.
    assert q.impact * np.sin(q.obliquity) < 0


def test_derivative_and_periodicity():
    s = np.array([-.48, .64, .6])
    n = np.array([0., .96, .28])
    d = 1e-5
    a, b, c = project(s, n, 5., [-d, d, d + 2 * np.pi]).impact
    np.testing.assert_allclose(b, c, rtol=0, atol=3e-15)
    np.testing.assert_allclose((b - a) / (2*d), 5 * s[0] * n[1], rtol=3e-11)


def test_invalid():
    s = [1., 0., 0.]
    n = [0., 1., 0.]
    for args in [(s, n, 0., 0.), (s, n, 1., np.nan), (s, [0., 0., 2.], 1., 0.),
                 ([0., 0., 1.], n, 1., 0.), (s, n, 1., np.pi/2)]:
        with pytest.raises(ValueError):
            project(*args)
