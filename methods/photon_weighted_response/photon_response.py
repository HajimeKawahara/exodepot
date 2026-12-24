"""Cache an ExoJAX Gaussian response for fixed illumination and geometry."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from exojax.postproc.response import ipgauss_variable_sampling
from exojax.utils.constants import c
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Response:
    size: int
    start: np.ndarray
    weights: np.ndarray

    def sample(self, depths):
        """Apply to one JAX spectrum or a batch with wavenumber last."""
        d = jnp.asarray(depths)
        if d.shape[-1] != self.size:
            raise ValueError("depths must match the incident grid")
        indices = jnp.asarray(self.start)[:, None] + jnp.arange(self.weights.shape[1])
        return (d[..., indices] * self.weights).sum(axis=-1)

    def matrix(self):
        """Return a SciPy matrix for host evaluation or adjoint products."""
        width = self.weights.shape[1]
        indices = self.start[:, None] + np.arange(width)
        indptr = np.arange(len(self.start) + 1) * width
        return csr_matrix(
            (self.weights.ravel(), indices.ravel(), indptr), shape=(len(self.start), self.size)
        )


@jax.jit
def _rows(grid, nodes, quad, sigma, velocity, time, photons):
    def pixel(flux, nu, target, width, rv):
        beta = jnp.full_like(target, width)
        return quad @ ipgauss_variable_sampling(target, nu, flux, beta, rv)

    kernels = jax.vmap(jax.grad(pixel), in_axes=(0, 0, 0, 0, None))

    def exposure(row):
        rv, flux = row
        return flux * kernels(flux, grid, nodes, sigma, rv)

    return jnp.einsum("e,epk->pk", time, jax.lax.map(exposure, (velocity, photons)))


def response(grid, nodes, quad, sigma, velocity, time, photons, *, extent=8.0, batch=128):
    """Build normalized rows for finite pixels and one or more exposures."""
    if not jax.config.x64_enabled:
        raise RuntimeError("enable JAX_ENABLE_X64=true before building the response")
    arrays = [np.asarray(a, float) for a in (grid, nodes, quad, sigma, velocity, time, photons)]
    grid, nodes, quad, sigma, velocity, time, photons = arrays
    if any(not a.size or not np.isfinite(a).all() for a in arrays):
        raise ValueError("inputs must be nonempty and finite")
    if grid.ndim != 1 or len(grid) < 2 or (grid <= 0).any() or (np.diff(grid) <= 0).any():
        raise ValueError("expected increasing positive wavenumbers")
    step = np.diff(np.log(grid))
    if not np.allclose(step, step.mean(), rtol=1e-7, atol=1e-14):
        raise ValueError("grid must be log-spaced")
    if nodes.ndim != 2 or quad.shape != (nodes.shape[1],) or sigma.shape != (len(nodes),):
        raise ValueError("expected nodes[pixel, node], quad[node], sigma[pixel]")
    if (
        velocity.ndim != 1
        or time.shape != velocity.shape
        or photons.shape != (len(time), len(grid))
    ):
        raise ValueError("expected velocity and time vectors and photons[exposure, grid]")
    if (nodes <= 0).any() or (sigma <= 0).any() or not np.isfinite(extent) or extent <= 0:
        raise ValueError("nodes, widths and extent must be positive")
    if (photons < 0).any() or any((a < 0).any() or a.max() == 0 for a in (time, quad)):
        raise ValueError("use nonnegative photons and nonnegative weights with positive sums")
    if not isinstance(batch, int) or batch < 1:
        raise ValueError("batch must be a positive integer")

    # A positive RV centers the kernel at a higher incident wavenumber.
    low = nodes.min(1) * np.exp((velocity.min() - extent * sigma) / c)
    high = nodes.max(1) * np.exp((velocity.max() + extent * sigma) / c)
    if low.min() < grid[0] or high.max() > grid[-1]:
        raise ValueError("grid truncates requested Gaussian support")
    start = np.searchsorted(grid, low, side="right") - 1
    stop = np.searchsorted(grid, high) + 1
    width = int(max(stop - start))
    start = np.minimum(start, len(grid) - width)
    weights = np.empty((len(nodes), width))
    for left in range(0, len(nodes), batch):
        rows = slice(left, left + batch)
        ix = start[rows, None] + np.arange(width)
        weights[rows] = _rows(
            grid[ix], nodes[rows], quad, sigma[rows], velocity, time, photons[:, ix]
        )
    total = weights.sum(axis=1, keepdims=True)
    if not np.isfinite(total).all() or (total <= 0).any():
        raise ValueError("each pixel requires a positive finite photon denominator")
    return Response(len(grid), start, weights / total)
