"""Passive scalar wave propagation on each side of a thin source."""
import numpy as np


def load(k, length, end=None):
    """Return input admittance, absorbed powers per layer and transmitted power.

    Use u'' + k**2 u = 0 with outward coordinate, continuous u and u',
    a unit RMS amplitude at the input and final admittance u'/(i*u).
    The default end is an outgoing wave in the last medium.
    """
    k = np.asarray(k, complex)
    if np.iscomplexobj(length):
        raise ValueError("Use real lengths")
    length = np.asarray(length, float)
    if k.ndim != 1 or not len(k) or k.shape != length.shape:
        raise ValueError("Use matched nonempty vectors")
    y = k[-1] if end is None else complex(end)
    if (not np.isfinite(k).all() or not np.isfinite(length).all()
            or not np.isfinite(y) or y.real <= 0 or np.any(k.real <= 0)
            or np.any(k.imag < 0) or np.any(length < 0)):
        raise ValueError("Expected passive media and positive real terminal admittance")

    terminal = y.real
    phase = np.exp(1j*k*length)
    scale = np.empty_like(k)
    rear = np.empty_like(k)
    for i in range(len(k)-1, -1, -1):
        r = (k[i]-y) / (k[i]+y)
        rear[i] = phase[i]*r
        front = phase[i]*rear[i]
        scale[i] = 1 / (1+front)
        y = k[i]*(1-front)*scale[i]

    # The two amplitudes are referenced to opposite faces to avoid growing waves.
    ratio = (phase+rear)*scale
    amplitude = np.cumprod(np.r_[1., ratio])
    a = amplitude[:-1]*scale
    c = a*rear
    x = 2*k.imag*length
    decay = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x > 0)
    cross = np.exp(-x/2)*np.sinc(k.real*length/np.pi)
    # Average |u|^2, retaining reflected interference.
    mean = (abs(a)**2+abs(c)**2)*decay + 2*(a*c.conj()).real*cross
    loss = 2*k.real*k.imag*length*mean
    transmitted = abs(amplitude[-1])**2*terminal
    return y, loss, transmitted


def drive(left, right, power):
    """RMS speed, total power and RMS traction given impedances and left power."""
    left, right, power = complex(left), complex(right), float(power)
    if (not all(np.isfinite([left, right, power])) or
            min(left.real, right.real) <= 0 or power < 0):
        raise ValueError("Expected dissipative loads and nonnegative power")
    v = np.sqrt(power/left.real)
    return v, (left+right).real*v*v, abs(left+right)*v
