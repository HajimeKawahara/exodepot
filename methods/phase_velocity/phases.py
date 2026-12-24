"""Integrate phase occupancy in bins for a smooth, saturating velocity."""

import jax.numpy as jnp
import numpy as np
from exojax.postproc.spin_rotation import integrated_rotkernel_trans


def phase_velocity(edges, speed, steepness=0.):
    """Return two conditional bin masses for negative and positive velocities.

    Parameters broadcast over all axes except the final bin axis. Uniform
    phase gives each half a weight of one half. Missing tails stay missing.
    """
    if any(np.iscomplexobj(x) for x in (edges, speed, steepness)):
        raise ValueError("Expected real inputs")
    e, a, b = (np.asarray(x, float) for x in (edges, speed, steepness))
    if e.ndim != 1 or len(e) < 2 or not np.all(np.diff(e) > 0):
        raise ValueError("Expected increasing bin edges")
    if not all(x.size and np.isfinite(x).all() for x in (e, a, b)):
        raise ValueError("Expected finite nonempty arrays")
    if a.min() <= 0 or b.min() < 0:
        raise ValueError("Require positive speed and nonnegative steepness")
    r = np.clip(e / a[..., None], -1., 1.)
    b = b[..., None]
    # Invert tanh(b sin(phi)) / tanh(b) in the interior only.
    q = np.where(abs(r) < 1, r, 0.)
    x = np.arctanh(q * np.tanh(b)) / np.where(b == 0, 1., b)
    x = np.where((abs(r) == 1) | (b == 0), r, x)
    halves = jnp.asarray(np.stack((np.minimum(x, 0.), np.maximum(x, 0.)), axis=-2))
    return 2 * integrated_rotkernel_trans(halves[..., :-1], halves[..., 1:])
