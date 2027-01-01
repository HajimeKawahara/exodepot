import numpy as np
import pytest

from limb import tangent
from methods.roche_projection.roche import project_roche


def test_sphere_and_symmetry_axes():
    a = np.linspace(-np.pi, np.pi, 15).reshape(5, 3)
    circle = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=-1)
    np.testing.assert_allclose(tangent(a, [0, 1, 0], 0), circle, atol=1e-14)
    for w in (0.12, 0.4):
        np.testing.assert_allclose(tangent(a, [0, 0, 1], w), circle, atol=1e-14)
        np.testing.assert_allclose(tangent(0, [1, 0, 0], w), [1/(1+w/2), 0, 0], atol=1e-14)


def test_gravity_and_potential():
    a = np.linspace(-np.pi, np.pi, 2049)
    spin = np.array([-2, 1, 2]) / 3
    n = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=-1)
    for w in (0.012, 0.15, 0.4):
        p = tangent(a, spin, w)
        r = np.linalg.norm(p, axis=1)
        u = p - (p @ spin)[:, None]*spin
        g = p / r[:, None]**3 - w*u
        np.testing.assert_allclose(1/r + 0.5*w*(u*u).sum(1), 1+w/2, rtol=0, atol=2e-14)
        np.testing.assert_allclose(g/np.linalg.norm(g, axis=1)[:, None], n, rtol=0, atol=2e-14)
        np.testing.assert_allclose(tangent(a, -spin, w), p, rtol=0, atol=2e-14)


def test_independent_ray_intersections_and_disk_offsets():
    a = np.linspace(0, 2*np.pi, 512, endpoint=False)
    n = np.column_stack([np.cos(a), np.sin(a)])
    for w in (0, 0.2, 0.4):
        for spin in ([0, 1, 0], [0, .6, .8], [-.6, .8, 0]):
            p = tangent(a, spin, w)[:, :2]
            for sign in (-1, 1):
                inside = project_roche(*(p+sign*1e-8*n).T, spin, w).visible
                assert np.all(inside == (sign < 0))
                centers = p + sign*.1*n
                dist = np.linalg.norm(centers[:, None]-p[None], axis=2)
                np.testing.assert_allclose(dist.min(1), .1, rtol=0, atol=5e-14)


def test_domain():
    for args in [(np.nan, [0, 0, 1], 0), (0, [1, 0, 0], .41),
                 (0, [1, 1, 0], 0), (0, [1, 0], 0), (0, [0, 1, 0], -.1)]:
        with pytest.raises(ValueError):
            tangent(*args)
