"""Bidirectional scattering of coupled channels without a long transfer product."""
import numpy as np


def cascade(steps):
    """Convert consecutive transfer steps to scattering, preserving channel order.

    Each step maps [forward, backward] on one face to [forward, backward]
    on the next. The input has shape (..., layers, 2*m, 2*m). The returned
    matrix maps incident [left, right] to outgoing [right, left]. Also return
    phase and log absolute determinant of the total backward transfer block.
    """
    a = np.asarray(steps, complex)
    if (a.ndim < 3 or not a.size or a.shape[-1] != a.shape[-2]
            or a.shape[-1] % 2 or not np.isfinite(a).all()):
        raise ValueError("Expected finite nonempty even square transfer steps")

    n = a.shape[-1]//2
    f = g = np.broadcast_to(np.eye(n, dtype=complex), a.shape[:-3]+(n, n))
    right = left = np.zeros_like(f)
    phase, logabs = 1., 0.
    for t in np.moveaxis(a, -3, 0):
        u, v = t[..., :n, :n], t[..., :n, n:]
        w, x = t[..., n:, :n], t[..., n:, n:]
        # Express the backward field on the next face in terms of the
        # backward field on this face and the incident field on the left.
        q = w@right+x
        p, l = np.linalg.slogdet(q)
        phase, logabs = phase*p, logabs+l
        rhs = np.concatenate((u@right+v, g), axis=-2)
        r = np.linalg.solve(q.swapaxes(-1, -2), rhs.swapaxes(-1, -2))
        right, g = np.split(r.swapaxes(-1, -2), 2, axis=-2)
        wf = w@f
        left = left-g@wf
        f = u@f-right@wf
    return np.block([[f, right], [left, g]]), phase, logabs
