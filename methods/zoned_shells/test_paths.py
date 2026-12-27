"""Analytic and independent midpoint checks for straight rays through cones."""

import numpy as np
import pytest

from paths import zoned_shell_paths


def totals(path, n):
    return np.stack([np.bincount(k, w, minlength=n) for k, w in zip(path.layer, path.length)])


def test_core_limb_and_exterior():
    rays = zoned_shell_paths([[2.0, 3.0, 5.0]], [], [0.0, 2.0, 3.0, 5.0, 7.0], 0.0, 1.0)
    a, b = np.sqrt(5), np.sqrt(21)
    np.testing.assert_allclose(
        totals(rays, 2), [[1, 2], [2 * a, 2 * (b - a)], [0, 8], [0, 0], [0, 0]]
    )
    assert rays.surface_cosine[0] == 1.0
    assert np.isnan(rays.surface_cosine[1:]).all()
    outside = zoned_shell_paths([[2.0, 3.0]], [], [4.0], 0.0, 0.0)
    assert outside.length.sum() == 0.0


def test_zones_have_independent_tops_and_shells():
    edges = [[1.0, np.sqrt(80)], [1.0, np.sqrt(17), 5.0], [1.0, np.sqrt(52)]]
    rays = zoned_shell_paths(edges, [-0.6, 0.6], [4.0, 4.0], 0.0, [1.0, -1.0])
    np.testing.assert_allclose(totals(rays, 4), [[5, 2, 4, 3]] * 2)
    # Layer label changes must appear in the correct order on both rays.
    for i in range(2):
        labels = rays.layer[i, rays.length[i] > 1e-12]
        seq = labels[np.r_[True, np.diff(labels) != 0]]
        np.testing.assert_array_equal(seq, [0, 2, 1, 2, 3][:: 1 - 2 * i])


def test_two_cone_crossings_and_parallel_generator():
    r = [1.0, np.sqrt(34.0)]
    # At b=3, mu=3/sqrt(9+z^2) crosses 0.6 at -4 and 4.
    # For p=d=0.6 the quadratic is linear and the crossing is at 4.
    rays = zoned_shell_paths([r, r], [0.6], [3.0, 3.0], [3.0, 0.6], [0.0, 0.6])
    np.testing.assert_allclose(totals(rays, 2), [[2.0, 8.0], [9.0, 1.0]])


def test_plane_and_empty_zone():
    rays = zoned_shell_paths([[1.0], [1.0, 4.0]], [0.0], [0.0, 0.0, 2.0], 0.0, [1.0, -1.0, 1.0])
    np.testing.assert_allclose(totals(rays, 1).ravel(), [3.0, 0.0, np.sqrt(12.0)])


def test_oblique_rays_against_midpoint_integration():
    b = np.array([0.2, 0.9, 1.25, 1.55])
    d = 0.53
    p = b * np.array([0.2, -0.5, 0.4, -0.7])
    edges = [[1.0, 1.4, 2.1], [1.0, 1.7], [1.0, 1.5, 2.3]]
    rays = zoned_shell_paths(edges, [-0.45, 0.12], b, p, d)
    step = 1e-4
    z = np.arange(-23000, 23000) * step + step / 2
    for row, (q, v) in enumerate(zip(b, p)):
        r = np.hypot(q, z)
        mu = (v + d * z) / r
        visible = (q >= 1.0) | (z > 0)
        reference = []
        for lo, hi, rad in zip([-1.0, -0.45, 0.12], [-0.45, 0.12, 1.0], edges):
            mask = visible & (mu >= lo) & (mu < hi)
            reference.extend(step * np.histogram(r[mask], rad)[0])
        np.testing.assert_allclose(totals(rays, 5)[row], reference, atol=3 * step)


def test_invalid_geometry():
    with pytest.raises(ValueError):
        zoned_shell_paths([[1.0, 2.0], [0.9, 2.0]], [0.0], [1.0], 0.0, 1.0)
    with pytest.raises(ValueError):
        zoned_shell_paths([[1.0, 2.0]], [], [1.0], 0.1, 1.0)


def test_phase_reflection_and_scaling():
    b = np.linspace(0.1, 2.1, 35)
    p = b * np.cos(np.arange(len(b))) * 0.8
    edges = [[1.0, 1.01, 1.5], [1.0, 1.6], [1.0, 1.4, 2.0]]
    a = zoned_shell_paths(edges, [-0.42, 0.2], b, p, 0.5)
    # Flipping the axis also reverses the zone list and negates the cuts.
    f = 8.0
    other = zoned_shell_paths(
        [np.array(r) * f for r in edges[::-1]], [-0.2, 0.42], f * b, -f * p, -0.5
    )
    np.testing.assert_allclose(totals(a, 5), totals(other, 5)[:, [3, 4, 2, 0, 1]] / f, atol=1e-13)
    np.testing.assert_allclose(a.surface_cosine, -other.surface_cosine, equal_nan=True)


def test_signed_segment_starts_across_empty_zone():
    # At b=2, mu=2/r exceeds 0.6 between z=-8/3 and +8/3.
    args = [[1.0, np.sqrt(29.0)], [1.0]], [0.6], [2.0, 6.0], [2.0, 0.0], 0.0
    rays = zoned_shell_paths(*args, return_start=True)
    layer, length, surface = zoned_shell_paths(*args)
    np.testing.assert_array_equal(rays.layer, layer)
    np.testing.assert_array_equal(rays.length, length)
    np.testing.assert_allclose(rays.surface_cosine, surface, equal_nan=True)
    np.testing.assert_allclose(rays.start, [[-5.0, 8.0 / 3.0], [0.0, 0.0]])
    np.testing.assert_allclose(rays.start + length, [[-8.0 / 3.0, 5.0], [0.0, 0.0]])


def test_signed_starts_on_a_core_hit():
    rays = zoned_shell_paths([[1.0, 1.5, 3.0]], [], [0.0], 0.0, 1.0, return_start=True)
    np.testing.assert_allclose(rays.start, [[1.0, 1.5]])
    np.testing.assert_allclose(rays.start + rays.length, [[1.5, 3.0]])


def test_exojax_shell_visits():
    jax = pytest.importorskip("jax")
    rt = pytest.importorskip("exojax.rt")
    if not hasattr(rt, "spherical_shell_paths"):
        pytest.skip("Requires ExoJAX with ordered spherical shell paths")
    edges = [[1.0], [1.0, 1.03, 1.3], [1.0, 1.04, 1.7, 2.0]]
    b = np.r_[np.linspace(0, 2.1, 80), 1.0, 1.03, 1.7, 2.0]
    args = edges, [-0.2, 0.2], b, 0.6 * b * np.cos(np.arange(len(b))), 0.75
    ref = zoned_shell_paths(*args, return_start=True)
    with jax.enable_x64(True):
        x = zoned_shell_paths(*args, shell_paths=rt.spherical_shell_paths, return_start=True)
    np.testing.assert_allclose(x.surface_cosine, ref.surface_cosine, equal_nan=True)
    np.testing.assert_allclose(totals(x, 5), totals(ref, 5), atol=2.0e-14, rtol=0)

    def moments(path):
        z = path.start + 0.5 * path.length
        return np.stack([np.bincount(k, m, minlength=5) for k, m in zip(path.layer, path.length * z)])

    np.testing.assert_allclose(moments(x), moments(ref), atol=3.0e-14, rtol=0)

    def order(path, i):
        a = path.layer[i, path.length[i] > 2.0e-14]
        return a[:1].tolist() + a[1:][np.diff(a) != 0].tolist()

    for i in range(len(b)):
        assert order(x, i) == order(ref, i)
