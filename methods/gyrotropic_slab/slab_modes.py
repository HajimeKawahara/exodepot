"""Transverse electromagnetic modes in an anisotropic layered medium."""
from typing import NamedTuple

import numpy as np


class Modes(NamedTuple):
    index: np.ndarray
    ex: np.ndarray
    ey: np.ndarray
    ez: np.ndarray
    bx: np.ndarray
    by: np.ndarray
    bz: np.ndarray


def modes(width, plus, minus, parallel):
    """Discretize a passive gyrotropic slab with Ez = Bz = 0 at both x edges.

    Widths are in units c/omega. The last axis of each output counts
    modes propagating or decaying along +z. Each input is a cell vector.
    """
    if np.iscomplexobj(width):
        raise ValueError("Expected real widths")
    h = np.asarray(width, dtype=float)
    p, m, a = (np.asarray(x, dtype=complex) for x in (plus, minus, parallel))
    if (h.ndim != 1 or not h.size or np.any(h <= 0.) or not np.isfinite(h).all()
            or any(x.shape != h.shape or not np.isfinite(x).all()
                   or np.any(x.imag < 0.) for x in (p, m, a))):
        raise ValueError("Expected positive widths and passive permittivities")

    # The fluxes in the two second derivatives are dy/dx and (1/a) dy/dx.
    def gradient(step):
        path = .5*(step[1:]+step[:-1])
        if np.any(path == 0.):
            raise ValueError("Singular interface coefficient")
        return np.pad(np.diff(np.eye(len(h)), axis=0)/path[:, None], ((1, 1), (0, 0)))

    G = gradient(h)
    H = gradient(h*a)
    u, v = (p+m)/2., .5j*(p-m)
    # D_x = u Ex + v Ey. The eigenvalue is the squared axial index.
    A = np.eye(len(h))+np.diff(H, axis=0)/h[:, None]
    M = np.block([[A*u, A*v],
                  [-np.diag(v), np.diag(u)+np.diff(G, axis=0)/h[:, None]]])
    value, E = np.linalg.eig(M)
    k = np.sqrt(value)
    k = np.where(k.imag < 0., -k, k)
    if np.any(k == 0.):
        raise ValueError("Zero axial index at cutoff")
    ex, ey = np.split(E, 2)
    if all(np.all(x.imag == 0.) for x in (p, m, a)):
        # Resolve roundoff in the sign of the imaginary part of propagating modes.
        by = (u[:, None]*ex+v[:, None]*ey)/k
        flux = h@(ex*by.conj()+ey*(k*ey).conj()).real
        flip = (abs(k.imag) < 1.e-10*abs(k)) & (flux < 0.)
        k[flip] *= -1.
    bx = -k*ey
    by = (u[:, None]*ex+v[:, None]*ey)/k
    return Modes(k, ex, ey, 1j*(H@by), bx, by, -1j*(G@ey))
