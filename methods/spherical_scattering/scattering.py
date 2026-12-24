"""Coherent isotropic scattering and radiative heating in static shells."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from methods.spherical_shell_transfer.spherical import (
    ShellRadiation,
    spherical_shell_transfer,
)


class Scattering(NamedTuple):
    radiation: ShellRadiation
    heating: jax.Array
    residual: jax.Array


@jax.jit
def scatter(paths, absorption, scattering, thermal, left, right, weights):
    """Solve for J separately at each frequency via a dense shell response.

    absorption and scattering are nonnegative coefficients per length.
    thermal is the true absorption source intensity. Each has shape (shell, frequency).
    Boundary spectra are (ray, frequency). Positive heating means energy gained
    by material per volume and spectral unit, assuming spherical symmetry.
    """
    if absorption.shape != scattering.shape or thermal.shape != absorption.shape:
        raise ValueError("Match all three shell spectra")
    extinction = absorption + scattering

    def sweep(emission, a, b):
        return spherical_shell_transfer(paths, extinction, emission, a, b, weights)

    # J = direct + K J. Probe one emitting shell at a time, all frequencies at once.
    emission = absorption * thermal
    direct = sweep(emission, left, right).mean_intensity
    identity = jnp.eye(absorption.shape[0], dtype=direct.dtype)

    def column(basis):
        return sweep(
            scattering * basis[:, None], jnp.zeros_like(left), jnp.zeros_like(right)
        ).mean_intensity.T

    response = jax.vmap(column, out_axes=-1)(identity)
    mean = jnp.linalg.solve(identity - response, direct.T[..., None])[..., 0].T
    field = sweep(emission + scattering * mean, left, right)
    heating = 4 * jnp.pi * absorption * (field.mean_intensity - thermal)
    heating = jnp.where(field.volume[:, None] > 0, heating, jnp.nan)
    return Scattering(field, heating, field.mean_intensity - mean)
