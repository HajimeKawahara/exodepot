import jax
import jax.numpy as jnp
import numpy as np
import pytest

from methods.spherical_shell_transfer.spherical import (
    spherical_shell_paths,
    spherical_shell_transfer,
)
from methods.moving_line_overlap.overlap import moving_transfer


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def sample(shift, centers, grid):
    paths = spherical_shell_paths(jnp.array([2.0, 1.0]), jnp.array([0.0, 1.5]))
    v = shift * jnp.ones_like(paths.length)
    line = jnp.ones((1, len(centers)))
    cont = jnp.full((1, len(grid)), 0.1)
    boundary = jnp.ones((2, len(grid)))
    return moving_transfer(
        paths,
        grid,
        jnp.full_like(grid, grid[1] - grid[0]),
        jnp.array(centers),
        line,
        0.6 * line,
        0.15 * line,
        v,
        cont,
        0.2 * cont,
        boundary,
        boundary,
        jnp.ones(2),
    )


def test_static_identical_lines_count_continuum_once():
    v = jnp.linspace(-10, 10, 201)
    field = sample(0.0, [0.0, 0.0], v)
    phi = jnp.exp(-(v**2) / 2) / np.sqrt(2 * np.pi)
    paths = spherical_shell_paths(jnp.array([2.0, 1.0]), jnp.array([0.0, 1.5]))
    boundary = jnp.ones((2, len(v)))
    ref = spherical_shell_transfer(
        paths,
        (0.1 + 1.2 * phi)[None, :],
        (0.02 + 0.3 * phi)[None, :],
        boundary,
        boundary,
        jnp.ones(2),
    )
    np.testing.assert_allclose(field.outgoing_right, ref.outgoing_right, rtol=2e-13)
    np.testing.assert_allclose(field.mean_intensity, ref.mean_intensity, rtol=2e-13)
    np.testing.assert_allclose(field.coverage, 1.0, atol=1e-12)


def test_reverse_shift_and_spectral_budget():
    grid = jnp.linspace(-12, 12, 241)
    field = sample(2.0, [-0.5, 0.5], grid)
    np.testing.assert_allclose(
        field.outgoing_right, field.outgoing_left[:, ::-1], atol=1e-12
    )
    assert grid[jnp.argmin(field.outgoing_right[0])] == pytest.approx(2.0)
    net = 0.1 * jnp.sum(2 - field.outgoing_right - field.outgoing_left)
    work = 0.1 * 0.1 * (field.mean_intensity - 0.2).sum(1) + (
        0.6 * field.line_mean - 0.15 * field.coverage
    ).sum(1)
    np.testing.assert_allclose(net, 2 * field.volume @ work, rtol=1e-12)


def test_truncation_remains_visible():
    field = sample(5.0, [0.0], jnp.linspace(-1, 1, 21))
    assert 0 < field.coverage.item() < 0.001
