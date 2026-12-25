"""Internal specific intensities along ExoJAX spherical shell paths."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from exojax.rt import spherical_shell_paths
from exojax.rt.chord import ShellPaths
from jax import Array, jit, lax, ops

__all__ = [
    "ShellPaths", "ShellRadiation", "spherical_shell_paths", "spherical_shell_transfer"
]


class ShellRadiation(NamedTuple):
    """Shell means and local responses, sampled volumes and boundary intensities."""

    mean_intensity: Array
    local_response: Array
    volume: Array
    outgoing_left: Array
    outgoing_right: Array


def _averages(tau: Array) -> tuple[Array, Array]:
    """Return (1 - exp(-tau)) / tau and its complementary path average."""
    small = jnp.abs(tau) < 0.05
    x = jnp.where(small, tau, 0.0)
    # Coefficients of (-tau)^k / (k + 2)! through k = 6.
    series = jnp.polyval(
        jnp.array(
            [1 / 40320, -1 / 5040, 1 / 720, -1 / 120, 1 / 24, -1 / 6, 1 / 2],
            dtype=x.dtype,
        ),
        x,
    )
    safe_tau = jnp.where(small, 1.0, tau)
    beta = jnp.where(small, 1 - x * series, -jnp.expm1(-safe_tau) / safe_tau)
    gamma = jnp.where(small, series, (1 - beta) / safe_tau)
    return beta, gamma


@jit
def spherical_shell_transfer(
    paths: ShellPaths,
    extinction: Array,
    emissivity: Array,
    incident_left: Array,
    incident_right: Array,
    ray_weight: Array,
) -> ShellRadiation:
    """Sweep both directions with prescribed, constant shell coefficients.

    Args:
        paths: Output of spherical_shell_paths for R rays and N shells.
        extinction: Extinction per unit length (N, F) at F spectral points.
        emissivity: Specific intensity emitted per unit length (N, F).
        incident_left: Right-going intensity (R, F) from the far exterior
            or the core surface where paths.hits_core is true.
        incident_right: Left-going intensity from the near exterior (R, F).
        ray_weight: Nonnegative projected areas (R,), including multiplicity.
            For spherical symmetry double the area of core hits to count
            the second, identical atmospheric interval behind the core.

    Returns:
        Mean intensity (N, F) averaged over both directions and weighted by
        area times segment length. The local response (N, F) differentiates
        each segment mean with respect to its emissivity at fixed entrance
        intensity, before averaging. Both are zero for unsampled shells.
        Volume (N,) is the sampled area times length per shell. Outgoing
        intensities (R, F) are labelled by the end they leave.
    """
    layer, length, _ = paths
    nray, nsegment = length.shape
    nlayer, nfreq = extinction.shape
    if nsegment != 2 * nlayer or emissivity.shape != extinction.shape:
        raise ValueError("Each shell needs matching extinction and emissivity spectra")
    if incident_left.shape != (nray, nfreq) or incident_right.shape != (nray, nfreq):
        raise ValueError("Each end needs one incident spectrum per ray")
    if ray_weight.shape != (nray,):
        raise ValueError("Expected one area weight per ray")

    weights = length.T * ray_weight
    volume = ops.segment_sum(weights.sum(axis=1), layer, nlayer)
    dtype = jnp.result_type(
        length, extinction, emissivity, incident_left, incident_right
    )

    def step(incoming, segment):
        i, ds, weight = segment
        ds = ds[:, None]
        tau = extinction[i] * ds
        beta, gamma = _averages(tau)
        response = ds * gamma
        outgoing = jnp.exp(-tau) * incoming + beta * ds * emissivity[i]
        mean = beta * incoming + response * emissivity[i]
        # Reduce over rays here to avoid storing a ray x segment x spectrum cube.
        return outgoing, (
            (weight[:, None] * mean).sum(axis=0),
            (weight[:, None] * response).sum(axis=0),
        )

    segments = (layer, length.T, weights)
    right, (forward, local) = lax.scan(step, incident_left.astype(dtype), segments)
    left, (backward, _) = lax.scan(
        step, incident_right.astype(dtype), segments, reverse=True
    )

    def average(values):
        total = ops.segment_sum(values, layer, nlayer)
        return total / jnp.where(volume > 0, volume, 1.0)[:, None]

    return ShellRadiation(
        average((forward + backward) / 2), average(local), volume, left, right
    )
