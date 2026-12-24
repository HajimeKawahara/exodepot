"""Opposite Doppler projections with shared bins for overlapping Gaussian lines."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, jit, lax, ops

from methods.spherical_shell_transfer.spherical import _averages


class LineField(NamedTuple):
    outgoing_left: Array
    outgoing_right: Array
    mean_intensity: Array
    line_mean: Array
    coverage: Array
    volume: Array


@jit
def moving_transfer(
    paths,
    grid,
    dv,
    centers,
    sigma,
    alpha_line,
    j_line,
    velocity,
    alpha_cont,
    j_cont,
    left,
    right,
    area,
):
    """Transfer on a shared velocity grid with quadrature weights dv.

    Line strengths are integrated over velocity, shaped (shell, line), as is
    the Gaussian standard deviation. velocity is the signed projection along
    the forward path for each (ray, segment). Continua are (shell, bin).
    """
    idx, length, _ = paths
    n, bins = alpha_cont.shape
    rays, segments = length.shape
    if (
        velocity.shape != length.shape
        or segments != 2 * n
        or area.shape != (rays,)
        or left.shape != (rays, bins)
        or right.shape != left.shape
        or grid.shape != (bins,)
        or dv.shape != grid.shape
        or j_cont.shape != (n, bins)
        or centers.ndim != 1
        or sigma.shape != (n, centers.size)
        or alpha_line.shape != sigma.shape
        or j_line.shape != sigma.shape
    ):
        raise ValueError("Inconsistent shell, ray, segment, line or bin dimensions")
    weights = length.T * area
    volume = ops.segment_sum(weights.sum(1), idx, n)
    dtype = jnp.result_type(
        length,
        grid,
        centers,
        sigma,
        velocity,
        alpha_line,
        j_line,
        alpha_cont,
        j_cont,
        left,
        right,
    )

    def sweep(incoming, sign):
        def step(intensity, segment):
            i, ds, v, w = segment
            offset = grid - centers[:, None] - sign * v[:, None, None]
            width = sigma[i, :, None]
            phi = jnp.exp(-0.5 * (offset / width) ** 2) / (jnp.sqrt(2 * jnp.pi) * width)
            # Sum opacity before exponentiating. Count the continuum only once.
            tau = ds[:, None] * (alpha_cont[i] + alpha_line[i] @ phi)
            emitted = ds[:, None] * (j_cont[i] + j_line[i] @ phi)
            beta, gamma = _averages(tau)
            mean = beta * intensity + gamma * emitted
            out = jnp.exp(-tau) * intensity + beta * emitted
            return out, (
                w @ mean,
                jnp.einsum("r,rlf,rf,f->l", w, phi, mean, dv),
                jnp.einsum("r,rlf,f->l", w, phi, dv),
            )

        return lax.scan(
            step,
            incoming.astype(dtype),
            (idx, length.T, velocity.T, weights),
            reverse=sign < 0,
        )

    out_right, forward = sweep(left, 1)
    out_left, backward = sweep(right, -1)

    def average(a, b):
        summed = ops.segment_sum((a + b) / 2, idx, n)
        return summed / jnp.where(volume > 0, volume, 1)[:, None]

    return LineField(
        out_left, out_right, *(average(a, b) for a, b in zip(forward, backward)), volume
    )
