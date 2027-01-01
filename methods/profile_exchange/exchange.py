"""Couple overlapping line profiles to a cell-averaged formal transfer solver."""

from typing import NamedTuple

import numpy as np


class Exchange(NamedTuple):
    mean: np.ndarray
    external: np.ndarray
    loss: np.ndarray
    response: np.ndarray
    background: np.ndarray
    line: np.ndarray


def exchange(weights, profile, opacity, emission, continuum, source, solve):
    """Compute shared transfer and the diagonal local emissivity response.

    Arrays use (line, bin, cell), (line, cell) and (bin, cell) in that order.
    The callback returns mean intensity and its diagonal derivative with
    respect to total emissivity at fixed opacity. Source means emissivity.
    """
    w = np.asarray(weights, float)
    p, t, j, tc, jc = map(np.asarray, (profile, opacity, emission, continuum, source))
    if (
        p.ndim != 3 or not p.size or w.shape != (p.shape[1],)
        or t.shape != p.shape[::2] or j.shape != t.shape
        or tc.shape != p.shape[1:] or jc.shape != tc.shape
    ):
        raise ValueError("Inconsistent line, bin or cell dimensions")
    if not all(np.isfinite(a).all() for a in (p, w, t, j, tc, jc)):
        raise ValueError("Nonfinite input")
    if (w <= 0).any() or (p < 0).any():
        raise ValueError("Require positive weights and nonnegative profiles")
    weighted = p * w[None, :, None]
    if not np.allclose(weighted.sum(axis=1), 1, rtol=1e-7, atol=0):
        raise ValueError("Normalize each profile on the quadrature first")
    k = tc + np.einsum("lkz,lz->kz", p, t)
    e = jc + np.einsum("lkz,lz->kz", p, j)
    intensity, local = solve(k, e)
    reference, _ = solve(tc, jc)
    for a in (intensity, local, reference):
        if np.shape(a) != tc.shape or not np.all(np.isfinite(a)):
            raise ValueError("Invalid solver output")
    mean = np.einsum("lkz,kz->lz", weighted, intensity)
    diag = np.einsum("lkz,lkz,kz->lz", weighted, p, local)
    change = intensity - reference
    return Exchange(
        mean,
        mean - diag * j,
        1 - diag * t,
        diag,
        change,
        t * mean - j,
    )
