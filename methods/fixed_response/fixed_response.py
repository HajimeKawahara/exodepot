"""Precompute a fixed ExoJAX Gaussian instrument response for row spectra."""

import jax
import jax.numpy as jnp
import numpy as np
from exojax.postproc.response import ipgauss_sampling
from exojax.utils.constants import c


def response_matrix(nusd, nus, beta, rv, varr_kernel):
    """Build R once outside jit. Apply spectra @ R with wavenumber last.

    Supply target and incident wavenumbers in cm^-1, Gaussian standard
    deviation, radial velocity and the centered kernel grid in km/s.
    """
    if not jax.config.x64_enabled:
        raise RuntimeError("Enable JAX_ENABLE_X64=true before building the response.")
    target, grid, velocity = (np.asarray(x, float) for x in (nusd, nus, varr_kernel))
    if any(x.ndim != 1 or not x.size or not np.isfinite(x).all()
           for x in (target, grid, velocity)):
        raise ValueError("Expected nonempty finite vectors.")
    if np.ndim(beta) or np.ndim(rv) or not np.isfinite([beta, rv]).all() or beta <= 0:
        raise ValueError("Expected finite scalar beta > 0 and finite scalar rv.")
    if len(grid) < 2 or grid[0] <= 0 or np.any(np.diff(grid) <= 0):
        raise ValueError("Expected increasing positive wavenumbers.")
    step = np.diff(np.log(grid))
    if not np.allclose(step, step.mean(), rtol=1e-6, atol=0):
        raise ValueError("Expected a log-spaced input grid.")
    if len(velocity) % 2 != 1 or velocity[len(velocity) // 2] != 0:
        raise ValueError("Expected an odd velocity grid centered on zero.")
    if not np.allclose(np.diff(velocity), c * step.mean(), rtol=1e-4, atol=0):
        raise ValueError("Velocity spacing must match the input grid.")
    query = target * (1 + rv / c)
    if target.min() <= 0 or query.min() < grid[0] or query.max() > grid[-1]:
        raise ValueError("Shifted samples must lie inside the input grid.")

    def row(i):
        unit = jax.nn.one_hot(i, len(grid), dtype=jnp.float64)
        return ipgauss_sampling(target, grid, unit, beta, rv, velocity)

    # Bound temporary FFT storage without materializing the full identity.
    return jax.lax.map(row, jnp.arange(len(grid)), batch_size=min(64, len(grid)))
