"""Finite pixel wings for line-by-line ExoJAX opacity on a supplied grid."""

import jax
import jax.numpy as jnp
from exojax.opacity.lpf.lpf import vvoigt


def add_lines(base, nu, centers, pixels, sigma, gamma, strength, radius):
    """Add layer-dependent Voigt lines within radius pixels of integer pixels.

    nu and centers are wavenumbers. Assign each line to its nearest pixel
    before calling. Pixels may lie outside the band. Keep radius static.
    base is (layers, samples). Widths and strengths are (layers, lines).
    """
    base, nu, centers, pixels, sigma, gamma, strength = map(
        jnp.asarray, (base, nu, centers, pixels, sigma, gamma, strength)
    )
    if not isinstance(radius, int) or radius < 0:
        raise ValueError("expected a nonnegative static integer radius")
    if nu.ndim != 1 or not nu.size or centers.ndim != 1:
        raise ValueError("expected wavenumber vectors and a nonempty grid")
    if pixels.shape != centers.shape or pixels.dtype.kind != "i":
        raise ValueError("expected one signed integer pixel per line")
    if base.ndim != 2 or base.shape[1] != nu.size or base.dtype.kind != "f":
        raise ValueError("expected a floating layer by sample matrix")
    if any(x.shape != (len(base), centers.size) for x in (sigma, gamma, strength)):
        raise ValueError("width and strength matrices must align with lines and layers")
    if not centers.size:
        return base

    i = pixels[:, None] + jnp.arange(-radius, radius + 1)
    inside = (i >= 0) & (i < nu.size)
    i = jnp.clip(i, 0, nu.size - 1)
    delta = nu[i] - centers[:, None]
    profiles = jax.vmap(vvoigt, (None, 0, 0))(delta, sigma, gamma)
    values = jnp.where(inside, strength[..., None] * profiles, 0.)
    return base.at[:, i].add(values.astype(base.dtype))
