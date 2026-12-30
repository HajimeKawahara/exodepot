"""Score discrete laser frequency comb offsets against an independent arc atlas."""

import numpy as np


def comb_scores(modes, offsets, atlas_nm, *, spacing_hz, origin_hz, sigma_kms):
    """Return scores (offset,) and signed nearest-line errors (offset, peak) in km/s.

    Evaluate the continuous comb solution at the lamp peak positions first.
    Each trial adds one integer to every mode. The atlas uses vacuum wavelengths.
    """
    m, n, atlas = np.asarray(modes, float), np.asarray(offsets), np.asarray(atlas_nm, float)
    if any(a.ndim != 1 or not a.size for a in (m, n, atlas)):
        raise ValueError("expected three nonempty vectors")
    if n.dtype.kind not in "iu" or np.unique(n).size != n.size:
        raise ValueError("supply distinct integer offsets")
    if not np.isfinite(m).all() or not np.isfinite(atlas).all() or np.any(atlas <= 0):
        raise ValueError("use finite modes and positive finite vacuum wavelengths")
    if not np.all(np.diff(atlas) > 0):
        raise ValueError("sort the atlas in strictly increasing order")
    params = (spacing_hz, origin_hz, sigma_kms)
    if any(np.ndim(p) or not np.isfinite(p) for p in params) or min(spacing_hz, sigma_kms) <= 0:
        raise ValueError("use a finite origin and positive finite spacing and width")

    c = 299792.458
    freq = (m + n[:, None]) * spacing_hz + origin_hz
    if not np.isfinite(freq).all() or np.any(freq <= 0):
        raise ValueError("every trial frequency must be positive and finite")
    wave = (c * 1e12) / freq
    i = np.searchsorted(atlas, wave)
    below = atlas[np.maximum(0, i - 1)]
    above = atlas[np.minimum(i, atlas.size - 1)]
    lo = c * np.log(wave / below)
    hi = c * np.log(wave / above)
    residual = np.where(abs(lo) <= abs(hi), lo, hi)
    return np.exp(-0.5 * (residual / sigma_kms)**2).sum(axis=1), residual
