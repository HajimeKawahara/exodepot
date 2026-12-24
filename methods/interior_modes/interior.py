"""Driven interior fields of a stack with decaying propagation factors."""
import numpy as np


def interior(interfaces, propagation, incident):
    """Return forward amplitudes at left faces and backward ones at right faces.

    For n layers of m modes use shape (n-1, 2*m, 2*m) for interfaces,
    (n, m) for one-way factors common to both directions and (2*m, k)
    for k sets of incident amplitudes. The ordering is forward then backward.
    A matrix at an interface maps the fields on its left to those on its
    right, without propagation. Each result has shape (n, m, k).
    """
    t, p, y = [np.asarray(x, dtype=complex) for x in (interfaces, propagation, incident)]
    if p.ndim != 2 or not p.size:
        raise ValueError("Expected an array of one-way factors.")
    n, m = p.shape
    if (t.shape != (n-1, 2*m, 2*m) or y.ndim != 2
            or y.shape[0] != 2*m or not y.shape[1]):
        raise ValueError("Check layer, channel and case dimensions.")
    if not all(np.isfinite(x).all() for x in (t, p, y)) or np.any(abs(p) > 1 + 1e-12):
        raise ValueError("Expected finite inputs and no propagation gain.")

    # At layer i the backward field at the right face is R[i] f[i] + g[i].
    r = np.empty((n, m, m), complex)
    g = np.empty((n, m, y.shape[1]), complex)
    r[-1], g[-1] = 0., y[m:]
    for i in reversed(range(n-1)):
        a, b = t[i, :m, :m], t[i, :m, m:]
        c, d = t[i, m:, :m], t[i, m:, m:]
        load = p[i+1, :, None] * r[i+1]
        offset = p[i+1, :, None] * g[i+1]
        rhs = np.hstack(((load @ a - c)*p[i], offset))
        sol = np.linalg.solve(d - load @ b, rhs)
        r[i], g[i] = sol[:, :m], sol[:, m:]

    f = np.empty_like(g)
    f[0] = y[:m]
    for i in range(n):
        g[i] += r[i] @ f[i]
        if i+1 < n:
            f[i+1] = t[i, :m, :m] @ (p[i, :, None] * f[i]) + t[i, :m, m:] @ g[i]
    if not np.isfinite(g).all() or not np.isfinite(f).all():
        raise FloatingPointError("Ill-conditioned scattering problem.")
    return f, g
