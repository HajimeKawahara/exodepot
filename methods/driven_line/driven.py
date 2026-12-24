"""Response to distributed sources between two passive loads."""
from typing import NamedTuple
import numpy as np
from scipy.linalg import solve_banded


class Fields(NamedTuple):
    voltage: np.ndarray
    current: np.ndarray
    mean_voltage: np.ndarray


def driven(z, y, length, source, left, right, at=(0., 1.)):
    """Solve V' = i z I, I' = i y V + source with RMS phasors.

    z, y and length specify one value per layer. The source has shape
    (..., layers) and is uniform within each layer. The positive current
    points to the right. Outward I/V equals the load at either end.
    Return the fields at fractional positions in each layer (first axis)
    and the exact layer means of V with the same shape as source.
    """
    if np.iscomplexobj(length) or np.iscomplexobj(at):
        raise ValueError("Expected real lengths and positions")
    z, y, s = (np.asarray(a, complex) for a in (z, y, source))
    L, x = np.asarray(length, float), np.asarray(at, float)
    n = L.size
    if (not n or L.shape != (n,) or z.shape != L.shape or y.shape != L.shape
            or s.shape[-1:] != (n,) or not s.size or x.ndim != 1 or not x.size
            or np.ndim(left) or np.ndim(right)
            or not all(np.isfinite(a).all() for a in (z, y, L, s, x, left, right))
            or np.any(L <= 0) or np.any((x < 0) | (x > 1))
            or np.any(z.real <= 0) or np.any(y.real <= 0)
            or np.any(z.imag < 0) or np.any(y.imag < 0)
            or min(np.real(left), np.real(right)) < 0):
        raise ValueError("Expected uniform passive layers, passive loads and positions in [0,1]")

    q = np.sqrt(z*y)
    a, t = y/q, 1j*q*L
    e = np.exp(t)
    # Shift each traveling amplitude by half the constant particular
    # solution. The source term at the opposite face is p.
    h = 1j*s/y
    p = -.5*h*np.expm1(t)
    m = np.zeros((5, 2*n), complex)
    rhs = np.empty(s.shape[:-1]+(2*n,), complex)

    def row(j, start, values):
        for k, value in enumerate(values):
            col = start+k
            m[2+j-col, col] = value

    row(0, 0, (a[0]+left, (left-a[0])*e[0]))
    rhs[..., 0] = (a[0]-left)*p[..., 0]
    row(2*n-1, 2*n-2, ((right-a[-1])*e[-1], a[-1]+right))
    rhs[..., -1] = (a[-1]-right)*p[..., -1]
    j = np.arange(n-1)
    b = a[1:]/a[:-1]
    row(2*j+1, 2*j, (e[:-1], 1., -1., -e[1:]))
    row(2*j+2, 2*j, (e[:-1], -1., -b, b*e[1:]))
    rhs[..., 1:-1:2] = p[..., 1:]-p[..., :-1]
    rhs[..., 2::2] = -p[..., :-1]-b*p[..., 1:]
    sol = solve_banded((2, 2), m, rhs.reshape(-1, 2*n).T).T.reshape(rhs.shape)
    u, v = sol[..., ::2], sol[..., 1::2]

    d = x.reshape((-1,)+(1,)*s.ndim)*t
    f = u*np.exp(d)-.5*h*np.expm1(d)
    g = v*np.exp(t-d)-.5*h*np.expm1(t-d)
    phi = np.expm1(t)/t
    correction = 1.-phi
    small = abs(t) < .001
    w = t[small]
    correction[small] = -w*(.5+w*(1/6+w*(1/24+w*(1/120+w/720))))
    return Fields(f+g, a*(f-g), (u+v)*phi+h*correction)
