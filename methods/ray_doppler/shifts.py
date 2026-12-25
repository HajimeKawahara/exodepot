"""Sum distinct ray spectra at multiple velocity fields on a log wavelength grid."""

import jax
import jax.numpy as jnp
import numpy as np
from numba import njit, prange

from exojax.postproc.response import sampling
from exojax.utils.constants import c


@njit(cache=True, parallel=True)
def _sum(flux, weights, offsets):
    rays, bands, pixels = flux.shape
    result = np.zeros((len(offsets), bands, pixels))
    for m in prange(len(offsets)):
        for i in range(rays):
            start = int(np.floor(offsets[m, i]))
            frac = offsets[m, i] - start
            a, b = weights[i] * (1.0 - frac), weights[i] * frac
            lo, hi = max(0, -start), min(pixels, pixels - 1 - start)
            for k in range(bands):
                source, out = flux[i, k], result[m, k]
                for j in range(lo):
                    out[j] += weights[i] * source[0]
                for j in range(lo, hi):
                    out[j] += a * source[j + start] + b * source[j + start + 1]
                for j in range(hi, pixels):
                    out[j] += weights[i] * source[-1]
    return result


def ray_sum(spectra, weights, velocity, step):
    """Sum [ray, ..., pixel] spectra with an unnormalized weight per ray.

    Pixels increase in log wavelength. Both step and velocity[field, ray]
    are in c * delta ln(lambda), in km/s. Positive velocity redshifts.
    Each velocity applies to all bands of that ray. The result has shape
    [field, ..., pixel]. The edges have ExoJAX's constant extrapolation.
    """
    f, w, v = (np.asarray(a, dtype=float) for a in (spectra, weights, velocity))
    if f.ndim < 2 or not f.size or f.shape[-1] < 2 or w.shape != (len(f),):
        raise ValueError("Expected spectra and one weight per ray")
    if v.ndim != 2 or not len(v) or v.shape[1] != len(f):
        raise ValueError("Expected velocities indexed by field and ray")
    if np.ndim(step) or not np.isfinite(step) or step <= 0:
        raise ValueError("Expected a finite positive grid step")
    if not all(np.isfinite(a).all() for a in (w, v, f)):
        raise ValueError("Nonfinite rays")
    n = f.shape[-1]
    if np.max(np.abs(v)) > (n - 1) * step:
        raise ValueError("Shift exceeds the spectral span")
    # Every adjacent wavenumber ratio is the same. Sampling the reversed
    # pixel index once supplies both the integer and fractional offsets.
    with jax.enable_x64():
        index = jnp.arange(1 - n, n, dtype=float)
        nu = jnp.exp(index * (step / c))
        if not np.isfinite(nu).all() or not np.all(np.diff(nu) > 0):
            raise ValueError("Wavenumber ratios must be finite and resolved")
        offsets = sampling(jnp.ones(v.shape), nu, -index, c * jnp.expm1(v / c))
    a = np.ascontiguousarray(f.reshape(len(f), -1, n))
    return _sum(a, w, np.asarray(offsets)).reshape((len(v), *f.shape[1:]))
