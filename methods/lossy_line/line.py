"""Layer averages and both loss channels of a passive transmission line."""
from typing import NamedTuple
import numpy as np


class Response(NamedTuple):
    admittance: np.ndarray
    voltage2: np.ndarray
    current2: np.ndarray
    series: np.ndarray
    shunt: np.ndarray
    transmitted: np.ndarray


def response(z, y, length, end=None):
    """Solve V' = i z I and I' = i y V with a unit input RMS voltage.

    The last axis lists layers from input to output, with optional batches.
    V and I are continuous. Use a passive final I/V, or default to a
    forward wave in the last layer. Mean square amplitudes include
    interference. The two absorbed powers are integrated over each layer.
    """
    if np.iscomplexobj(length):
        raise ValueError("Lengths must be real")
    z, y, length = np.broadcast_arrays(
        np.asarray(z, complex), np.asarray(y, complex), np.asarray(length, float))
    if (not z.ndim or not z.shape[-1] or not all(
            np.isfinite(x).all() for x in (z, y, length))
            or np.any(length < 0) or np.any(z.real <= 0) or np.any(y.real <= 0)
            or np.any(z.imag < 0) or np.any(y.imag < 0)):
        raise ValueError("Expected passive layers with positive real coefficients")

    q = np.sqrt(z*y)
    a = y/q
    terminal = a[..., -1] if end is None else np.broadcast_to(
        np.asarray(end, complex), z.shape[:-1])
    if not np.isfinite(terminal).all() or np.any(terminal.real < 0):
        raise ValueError("The end must be passive")

    # Backward admittance recursion. Store voltage ratios and normalized
    # sums and differences of waves referenced to opposite faces.
    phase = 1j*q*length
    delta = np.expm1(phase)
    square = np.expm1(2*phase)
    prop = np.exp(phase)
    ratio, plus, minus = (np.empty_like(q) for _ in range(3))
    load = terminal
    for j in range(q.shape[-1]-1, -1, -1):
        u = a[..., j]
        gap = u-load
        den = 2*u + gap*square[..., j]
        ratio[..., j] = 2*u*prop[..., j]/den
        plus[..., j] = (2*u+gap*delta[..., j])/den
        minus[..., j] = (2*load-gap*delta[..., j])/den
        load = u*(2*load-gap*square[..., j])/den

    power = abs(np.cumprod(np.concatenate(
        [np.ones_like(q[..., :1]), ratio], axis=-1), axis=-1))**2
    # Integrate squared amplitudes without subtracting fluxes at nearby points.
    x, b = -phase.real, phase.imag
    d = np.divide(-np.expm1(-2*x), 2*x, out=np.ones_like(x), where=x > 0)
    c = np.exp(-x)*np.sinc(b/np.pi)
    odd = d-c
    small = abs(phase) < .01
    r, s = x[small]**2, b[small]**2
    odd[small] = np.exp(-x[small])*((r+s)/6 + (r*r-s*s)/120 + (r**3+s**3)/5040)
    even = d+c
    p = 0.5*power[..., :-1]
    voltage = p*(even*abs(plus)**2 + odd*abs(minus)**2)
    current = p*abs(a)**2*(even*abs(minus)**2 + odd*abs(plus)**2)
    return Response(load, voltage, current, z.imag*length*current,
                    y.imag*length*voltage, terminal.real*power[..., -1])
