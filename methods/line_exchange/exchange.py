"""Integrate local line brightening and darkening along a homogeneous segment."""

import jax.numpy as jnp

from methods.spherical_shell_transfer.spherical import _averages


def line_changes(incoming, source, line_source, depth, line_depth):
    """Return the positive and negative line contributions as unsigned intensities.

    Supply the incident intensity and total and line source functions in
    the same units. Both optical depths include the geometric path length.
    Array inputs broadcast. Invalid optical depths give NaN.
    """
    tau = jnp.asarray(depth, dtype=jnp.result_type(depth, line_depth, 1.0))
    valid = (line_depth >= 0) & (line_depth <= tau) & jnp.isfinite(tau)
    fraction = jnp.where(valid, line_depth / jnp.where(tau > 0, tau, 1), jnp.nan)

    def positive(a, b):
        # The local deviation b + (a - b) exp(-t) crosses zero at most once.
        distance = jnp.log1p(abs(a) / jnp.where(b == 0, 1, abs(b)))
        crossing = ((a > 0) & (b < 0)) | ((a <= 0) & (b > 0))
        cut = jnp.where(crossing, jnp.minimum(distance, tau), tau)
        length = jnp.where(a > 0, cut, tau - cut)
        # If only the end is positive its initial deviation is zero.
        beta, gamma = _averages(length)
        mean = beta * jnp.maximum(a, 0) + (gamma * length) * b
        return (fraction * length) * jnp.maximum(mean, 0)

    a = incoming - line_source
    b = source - line_source
    return positive(-a, -b), positive(a, b)
