"""Bound integrated line strengths from signed sums of logarithmic detector readings."""

import numpy as np
from scipy.signal import fftconvolve


def _array(x):
    if np.iscomplexobj(x):
        raise ValueError("Expected real data")
    a = np.asarray(x, dtype=float)
    if not a.size or not np.all(np.isfinite(a)):
        raise ValueError("Expected nonempty finite data")
    return a


def log_envelope(weights, scale, continuum_max, total_max=None):
    """Bound sum w log(1 + b(c + emission - loss)) along the last axis.

    Each row has one grey continuum c in [0, continuum_max]. The scale b,
    emission, loss and total flux must be nonnegative. If supplied, total_max
    bounds both c and total flux pointwise. See the example for the adjoint.
    """
    w, b = np.broadcast_arrays(_array(weights), _array(scale))
    if w.ndim == 0 or (b < 0).any() or _array(continuum_max).ndim or continuum_max < 0:
        raise ValueError("Need a channel axis and nonnegative scales and continuum bound")
    if total_max is not None and (_array(total_max).ndim or total_max < continuum_max):
        raise ValueError("Total bound must cover the continuum")
    with np.errstate(over="raise", invalid="raise"):
        # Positive coefficients of a polynomial on [0, 1] plus a Taylor remainder.
        x = b * continuum_max
        bias = (np.abs(w) * x**8).sum(-1) / 8
        for n in range(1, 8):
            bias += np.maximum(0, -(w * (-x)**n).sum(-1) / n)
        # Bound the derivative from both sides before applying the instrument adjoint.
        a = w * b
        minimum = 0.0 if total_max is None else a / (1 + b * total_max)
        return bias, np.maximum(a, minimum), np.maximum(-a, -minimum)


def area_support(response, step, sigma=0.0):
    """Upper response per integrated unit on a uniform grid along the last axis.

    For sigma zero use the rectangle sum. Positive sigma bounds positive mixtures
    of full, unit-area Gaussians of any center and dispersion at least sigma.
    """
    r = _array(response)
    if not r.ndim or _array(step).ndim or step <= 0 or _array(sigma).ndim or sigma < 0:
        raise ValueError("Need a sample axis, positive grid spacing and nonnegative width")
    if not sigma:
        return np.maximum(0, r.max(-1)) / step
    n = r.shape[-1]
    d = step * np.arange(-n, n + 1, dtype=float)
    peak = 1 / (np.sqrt(2 * np.pi) * sigma)
    kernel = peak * np.exp(-0.5 * (d / sigma)**2)
    value = fftconvolve(r, kernel.reshape((1,) * (r.ndim - 1) + (-1,)), axes=-1)
    mass = np.abs(r).sum(-1)
    margin = mass * (peak * (step / sigma)**2 / 8 + kernel[-1])
    return np.minimum(np.maximum(0, value.max(-1)) + margin, peak * np.maximum(r, 0).sum(-1))
