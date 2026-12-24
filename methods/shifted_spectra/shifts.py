"""A continuous shift search for a signed combination of sampled spectral channels."""

import numpy as np
from scipy.interpolate import CubicSpline, PPoly


def shifted_spectra(grid, flux, pixels, interval):
    """Return PPoly for flux[..., pixels - shift] under cubic spline interpolation."""
    x, y, p, bounds = [np.asarray(a, float) for a in (grid, flux, pixels, interval)]
    if p.ndim != 1 or not p.size or bounds.shape != (2,) or y.ndim == 0:
        raise ValueError("Expected a pixel vector, two bounds and a flux array")
    if not np.isfinite(p).all() or not np.isfinite(bounds).all():
        raise ValueError("Nonfinite pixels or bounds")
    spline = CubicSpline(x, y, axis=-1)
    lo, hi = bounds
    if lo >= hi or p.min() - hi < x[0] or p.max() - lo > x[-1]:
        raise ValueError("Require lo < hi and full spectral coverage")
    # Every pixel contributes its own set of break points.
    offsets = p[:, None] - x
    knots = np.unique(np.r_[lo, offsets[(offsets > lo) & (offsets < hi)], hi])
    left = knots[:-1, None]
    mid = left + 0.5 * np.diff(knots)[:, None]
    idx = np.searchsorted(x, p - mid).clip(1, len(x) - 1) - 1
    d = p - left - x[idx]
    a, b, c, e = np.moveaxis(spline.c[:, idx], 2, -1)
    d = d.reshape((len(left),) + (1,) * (y.ndim - 1) + (p.size,))
    # Change the local variable from wavelength to increasing shift.
    coeff = [-a, 3*a*d + b, -(3*a*d + 2*b)*d - c, ((a*d + b)*d + c)*d + e]
    return PPoly(np.stack(coeff), knots, extrapolate=False)


def peak_response(spectra, weights):
    """Return the maximum signed response and a maximizing shift on the closed interval."""
    w = np.asarray(weights, float)
    if w.shape != spectra.c.shape[2:] or not np.isfinite(w).all():
        raise ValueError("Expected one finite weight per output channel")
    coef = spectra.c.reshape(*spectra.c.shape[:2], -1) @ w.ravel()
    response = PPoly(coef, spectra.x, extrapolate=False)
    roots = response.derivative().roots(discontinuity=False, extrapolate=False)
    points = np.r_[response.x, roots[np.isfinite(roots)]]
    value = response(points)
    i = np.argmax(value)
    return value[i], points[i]
