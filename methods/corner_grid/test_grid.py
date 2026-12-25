"""Checks on synthetic unitless coordinates."""

import jax
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from grid import boxes, surface

jax.config.update("jax_enable_x64", True)

a = np.array([-2.0, -1.7, -0.4, 0.5, 1.4, 2.0])
b = np.array([-1.0, -0.9, 0.0, 0.3, 1.0, 2.0])
corner = (0.5, 0.0)
missing = (a[:, None] > 0.5) & (b[None, :] < 0.0)


def test_nonuniform_tensor_grid():
    v = np.random.default_rng(9).normal(size=(len(a), len(b), 2, 3))
    all_rows = surface(a, b, v)
    expected = CubicSpline(b, CubicSpline(a, v)(1.7))(-0.38)
    np.testing.assert_allclose(all_rows([1.7, -0.38]), expected, rtol=0.0, atol=2.0e-11)
    v[missing] = np.nan
    f = surface(a, b, v, corner)
    points = np.stack(np.meshgrid(a, b, indexing="ij"), -1)
    values = jax.jit(jax.vmap(f))(points.reshape(-1, 2)).reshape(v.shape)
    np.testing.assert_allclose(values, v, rtol=0.0, atol=2.0e-11, equal_nan=True)
    for x, y in [(-0.72, -0.4), (0.21, -0.82), (1.75, 0.01), (-1.49, 1.67)]:
        rows = []
        for j in range(len(b)):
            if y >= 0 and b[j] < 0:
                continue
            keep = ~missing[:, j]
            rows.append(CubicSpline(a[keep], v[keep, j])(x))
        expected = CubicSpline(b[-len(rows) :], rows)(y)
        np.testing.assert_allclose(f([x, y]), expected, rtol=0.0, atol=2.0e-11)
    np.testing.assert_allclose(
        f([0.2, -1.0e-13]), f([0.2, 0.0]), rtol=0.0, atol=2.0e-10
    )


def test_cubic_gradient_and_domain():
    v = a[:, None] ** 3 * (1.0 + b[None, :] ** 2)
    v[missing] = np.nan
    f = surface(a, b, v, corner)
    for u in (np.array([0.26, -0.22]), np.array([1.34, 0.68])):
        x, y = u
        np.testing.assert_allclose(f(u), x**3 * (1 + y * y), rtol=0.0, atol=2.0e-11)
        np.testing.assert_allclose(
            jax.grad(f)(u),
            [3 * x * x * (1 + y * y), 2 * y * x**3],
            rtol=0.0,
            atol=2.0e-10,
        )
    for p in ([2.1, 1.0], [-1.0, -2.0], [0.51, -0.01]):
        assert np.isnan(f(p))


def test_uniform_partition():
    start, width, mass = boxes([-2.0, -1.0, 2.0], [2.0, 2.0, 4.0], corner)
    np.testing.assert_allclose(mass, [2.5 / 10.5, 8.0 / 10.5])
    # Integrate x + 2y + z exactly by midpoint quadrature over the retained boxes.
    means = (start + 0.5 * width) @ np.array([1.0, 2.0, 1.0])
    np.testing.assert_allclose(mass @ means, (12 * 4.0 - 1.5 * 3.25) / 10.5)
    for lo, hi in [([1.0, 1.0], [2.0, 2.0]), ([-1.0, -1.0], [2.0, -0.2])]:
        p, d, w = boxes(lo, hi, corner)
        np.testing.assert_allclose(w, [1.0])
        np.testing.assert_allclose(p[0] + d[0], hi if hi[1] > 0.0 else [0.5, hi[1]])


def test_reject_bad_inputs():
    data = np.zeros(missing.shape)
    with pytest.raises(ValueError, match="excluded"):
        surface(a, b, data, corner)
    data[missing] = np.nan
    data[0, 0] = np.nan
    with pytest.raises(ValueError, match="retained"):
        surface(a, b, data, corner)
    with pytest.raises(ValueError, match="interior"):
        surface(a, b, data, (0.4, 0.0))
    with pytest.raises(ValueError, match="volume"):
        boxes([1.0, -1.0], [2.0, -0.01], corner)
