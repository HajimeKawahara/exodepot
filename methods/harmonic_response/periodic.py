"""Periodic forcing of linearized rate and energy equations."""
from typing import NamedTuple

import numpy as np
from scipy.linalg import qz, solve_triangular


class Response(NamedTuple):
    amplitude: np.ndarray
    residual: np.ndarray


def response(jacobian, capacity, omega, forcing):
    """Solve C dx/dt = J x + f at angular frequencies using exp(-i omega t).

    J and C have shape (n, n). Forcing and solution have shape
    (frequency, n, case). All columns use the same real frequencies.
    C may include algebraic rows. Each shifted system must be invertible.
    The residual is the relative norm of the defect per frequency and
    case, scaled by the sum of the norms of the three equation terms.
    """
    j, c, f = [np.asarray(a, complex) for a in (jacobian, capacity, forcing)]
    w = np.asarray(omega)
    if w.ndim != 1 or np.iscomplexobj(w):
        raise ValueError("Expected a vector of real angular frequencies.")
    w = w.astype(float)
    if (j.ndim != 2 or j.shape[0] != j.shape[1] or c.shape != j.shape
            or f.ndim != 3 or f.shape[:2] != (w.size, len(j)) or not f.size):
        raise ValueError("Check matrix, frequency and forcing dimensions.")
    if not all(np.isfinite(a).all() for a in (j, c, w, f)):
        raise ValueError("Use finite inputs.")

    a, b, q, z = qz(j, c, output="complex")
    js, cs = abs(a).max(), abs(b).max()
    left = q.conj().T.copy()
    x = np.empty_like(f)
    error = np.empty((len(w), f.shape[-1]))
    for i, rate in enumerate(-1j * w):
        matrix = rate * b - a
        scale = js + abs(rate) * cs
        if np.any(abs(matrix.diagonal()) <= 32 * np.finfo(float).eps * scale):
            raise np.linalg.LinAlgError("Unresolved or singular frequency.")
        x[i] = z @ solve_triangular(matrix, left @ f[i])
        u, v = rate * (c @ x[i]), j @ x[i]
        scale = np.maximum.reduce([abs(y).max(axis=0) for y in (u, v, f[i])])
        scale[scale == 0] = 1
        u, v, g = u / scale, v / scale, f[i] / scale
        r = np.linalg.norm(u - v - g, axis=0)
        d = sum(np.linalg.norm(y, axis=0) for y in (u, v, g))
        error[i] = np.divide(r, d, out=r.copy(), where=d > 0)
    if not (np.isfinite(x).all() and np.isfinite(error).all()):
        raise FloatingPointError("Nonfinite response. Rescale the equations.")
    return Response(x, error)
