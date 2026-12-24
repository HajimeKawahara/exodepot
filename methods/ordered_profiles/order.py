"""Support and maximizer of the spectral order imposed by a bound on line centers."""

import numpy as np
from scipy.ndimage import maximum_filter1d


def ordered_profile(weights, radius):
    """Maximize signed weights against profiles between zero and one.

    Return the support value and a maximizing Boolean profile per row.

    Velocity samples on the last axis are -n to n in grid units. A sample
    closer to every center in [-radius, radius] cannot be fainter. Supply
    an integer radius, rounded up for a conservative velocity constraint.
    """
    if np.iscomplexobj(weights):
        raise ValueError("Need finite real weights")
    a = np.asarray(weights, dtype=float)
    if not a.ndim or not a.size or a.shape[-1] % 2 == 0 or not np.isfinite(a).all():
        raise ValueError("Need an odd, nonempty grid of finite weights")
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("Need a nonnegative integer radius")
    if np.max(np.abs(a)) > np.finfo(float).max / (4 * a.shape[-1]):
        raise ValueError("Rescale weights before taking prefix sums")
    n = a.shape[-1] // 2
    m = min(n, int(radius))
    p = a.reshape(-1, 2 * n + 1)
    mid = p[:, n - m:n + m + 1]

    def prefix(x):
        return np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))

    left = prefix(p[:, :n - m][:, ::-1])
    right = prefix(p[:, n + m + 1:])
    # For each tail prefix, mark the central points forced to one.
    r = np.arange(min(n - m, 2 * m) + 1)
    forced = r + (r > 0)
    neg = prefix(np.minimum(mid, 0))
    lcost = neg[:, forced]
    rcost = neg[:, [-1]] - neg[:, 2 * m + 1 - forced]
    # Overlap would count negative weights twice. This can only lower
    # the score, and every overlapping pair also occurs in the full case.
    rows = np.arange(len(p))
    lscore, rscore = left[:, r] + lcost, right[:, r] + rcost
    i, j = lscore.argmax(1), rscore.argmax(1)
    partial = lscore[rows, i] + rscore[rows, j] + np.maximum(mid, 0).sum(1)

    # If a longer tail is selected, the center must be full and the two
    # tail lengths cannot differ by more than twice the radius.
    best = maximum_filter1d(right, 4 * m + 1, axis=1, mode="constant", cval=-np.inf)
    u = (left + best).argmax(1)
    whole = left[rows, u] + best[rows, u] + mid.sum(1)
    options = np.arange(right.shape[1])
    valid = np.abs(options - u[:, None]) <= 2 * m
    v = np.where(valid, right, -np.inf).argmax(1)
    full = whole > partial
    lo, hi = np.where(full, u, i), np.where(full, v, j)
    x = np.arange(-n, n + 1)
    mask = np.zeros(p.shape, dtype=bool)
    mask[:, n - m:n + m + 1] = full[:, None] | (mid > 0)
    # Take the union of both forced intervals, including their endpoints.
    for extent, pos in [(lo, -x), (hi, x)]:
        mask |= (extent[:, None] > 0) & (np.abs(pos - m) <= extent[:, None])
    profile = mask.reshape(a.shape)
    return (a * profile).sum(-1), profile
