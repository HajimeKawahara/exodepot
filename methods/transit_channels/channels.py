"""Separate two radiative channels of a transit with a rotating host."""

from operator import index

import numpy as np


def split_sky(sky, strips, velocities):
    """Return stellar and planetary parts of a (phase, strip+2, v, model) cube.

    The last two channels are an unweighted transmission diagnostic and
    the planetary source. The detector ignores the diagnostic.
    """
    x = np.asarray(sky)
    n, m = index(strips), index(velocities)
    if n < 1 or m < 1 or x.ndim != 4 or x.shape[1:3] != (n + 2, m):
        raise ValueError("Expected phase, stellar strips plus two, velocity, model")
    if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
        raise ValueError("Expected a finite real floating point cube")
    star = x.copy()
    star[:, -1, :, :] = 0
    source = np.zeros_like(x)
    source[:, -1, :, :] = x[:, -1, :, :]
    return star, source


def log_channels(blocked, returned):
    """Allocate -log(1 - blocked + returned) by averaging both insertion orders.

    Use signed flux fractions in the same continuum convention. Require
    positive flux in each one-channel calculation and in their combination.
    Return the full log signal and its two signed marginal contributions.
    """
    if np.iscomplexobj(blocked) or np.iscomplexobj(returned):
        raise ValueError("Flux fractions must be real")
    a, e = np.broadcast_arrays(np.asarray(blocked, float), np.asarray(returned, float))
    if not np.all(np.isfinite(a) & np.isfinite(e) & (a < 1) & (e > -1)):
        raise ValueError("Each individual flux must be finite and positive")
    with np.errstate(over='ignore'):
        d = e - a
    if not np.all(np.isfinite(d) & (d > -1)):
        raise ValueError("Total flux must be finite and positive")
    total = -np.log1p(d)
    # Form each change at its own scale, even for a very weak second term.
    def marginal(x, other):
        small = np.abs(x) < 0.5 * (1 + other)
        ratio = np.divide(x, 1 + other, out=np.zeros_like(d), where=small)
        after = np.where(small, -np.log1p(ratio), total + np.log1p(other))
        return 0.5 * (-np.log1p(x) + after)

    star = marginal(-a, e)
    source = marginal(e, -a)
    return total, star, source
