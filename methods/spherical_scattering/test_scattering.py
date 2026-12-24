import jax
import jax.numpy as jnp
import numpy as np
import pytest

from methods.spherical_shell_transfer.spherical import (
    spherical_shell_paths,
    spherical_shell_transfer,
)
from methods.spherical_scattering.scattering import scatter


@pytest.mark.parametrize("scattering", [0.0, 1.2])
def test_limits_and_energy_budget(scattering):
    with jax.enable_x64():
        paths = spherical_shell_paths(
            jnp.array([3.0, 2.0, 1.0]), jnp.array([0.5, 1.5, 2.5])
        )
        weights = jnp.array([2.0, 1.0, 3.0])
        a = jnp.array([[0.0, 0.1], [0.0, 0.8]])
        s = jnp.array([[1.0, 0.7], [0.2, 0.9]]) * scattering
        thermal = jnp.array([[1.0, 2.0], [3.0, 0.6]])
        left = jnp.array([[3.0, 1.0], [1.0, 3.0], [0.0, 1.0]])
        right = left / 3
        result = scatter(paths, a, s, thermal, left, right, weights)
        field = result.radiation
        net = weights @ (left + right - field.outgoing_left - field.outgoing_right)
        np.testing.assert_allclose(result.residual, 0, atol=1e-12)
        np.testing.assert_allclose(net[0], 0, atol=1e-12)
        np.testing.assert_allclose(
            2 * jnp.pi * net, field.volume @ result.heating, atol=1e-11
        )
        if scattering == 0:
            pure = spherical_shell_transfer(paths, a, a * thermal, left, right, weights)
            np.testing.assert_allclose(field.mean_intensity, pure.mean_intensity)
        else:
            assert not np.allclose(field.outgoing_right[:, 0], left[:, 0])
            beam = scatter(paths, a, s, thermal * 0, left, right, weights)
            glow = scatter(paths, a, s, thermal, left * 0, right * 0, weights)
            np.testing.assert_allclose(
                beam.heating + glow.heating, result.heating, atol=1e-12
            )


def test_isotropic_cavity():
    with jax.enable_x64():
        paths = spherical_shell_paths(jnp.array([2.0, 1.0]), jnp.array([0.5]))
        one = jnp.ones((1, 1))
        result = scatter(paths, one, 9 * one, one, one, one, one[0])
        np.testing.assert_allclose(result.heating, 0.0, atol=1e-12)
        np.testing.assert_allclose(result.radiation.outgoing_left, one)
