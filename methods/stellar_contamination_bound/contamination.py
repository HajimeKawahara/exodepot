"""Bound signed depth statistics over disk and transit chord fractions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Envelope:
    sampled: np.ndarray
    upper: np.ndarray


def envelope(weights, models, ratios, disk, chord, *, intervals=40):
    """Bracket the maximum per model over alternative stellar intensity ratios.

    Columns of models and ratios are spectra. Fractions in disk and chord
    each have shape (number of ratios, 2), in [low, high] order.
    """
    h, m, r, d, q = (np.asarray(a, float) for a in (weights, models, ratios, disk, chord))
    if any(not a.size or not np.isfinite(a).all() for a in (h, m, r, d, q)):
        raise ValueError("all inputs must be finite and nonempty")
    if h.ndim != 1 or m.ndim != 2 or r.ndim != 2 or len(h) != len(m) or len(h) != len(r):
        raise ValueError("expected a weight vector and spectra with channels on axis zero")
    if (m < 0).any() or (r < 0).any():
        raise ValueError("depths and intensity ratios must be nonnegative")
    if not isinstance(intervals, int) or intervals < 1:
        raise ValueError("intervals must be a positive integer")
    for limits in (d, q):
        if limits.shape != (r.shape[1], 2):
            raise ValueError("supply one interval per intensity ratio")
        if (limits < 0).any() or (limits > 1).any() or (limits[:, 0] > limits[:, 1]).any():
            raise ValueError("fractions must satisfy 0 <= low <= high <= 1")

    sampled = np.full(m.shape[1], -np.inf)
    upper = sampled.copy()
    for ratio, (lo, hi), ends in zip(r.T, d, q, strict=True):
        f = np.linspace(lo, hi, intervals + 1)[:, None]
        denominator = (1 - f) + f * ratio
        minimum = np.minimum(denominator[0], denominator[-1])
        if (minimum <= 0).any():
            raise ValueError("each disk denominator must be positive")
        step = (hi - lo) / intervals
        for g in ends:
            # Affine in g. Bound the error of linear interpolation in f
            # by step^2/8 times an upper bound on the second derivative.
            a = h * ((1 - g) + g * ratio)
            peak = ((a / denominator) @ m).max(axis=0)
            curvature = (2 * np.abs(a) * (ratio - 1) ** 2 / minimum**3) @ m
            sampled = np.maximum(sampled, peak)
            upper = np.maximum(upper, peak + step**2 * curvature / 8)
    if not np.isfinite(upper).all():
        raise FloatingPointError("rescale spectra or avoid near-zero disk intensity")
    return Envelope(sampled, upper)
