"""Maximum fractional loss in selected layers for an arbitrary passive end."""
import numpy as np


def _outer(x):
    return (x[..., :, None].conj() * x[..., None, :]).real


def maximum(k, length, weight):
    """Maximize weighted dissipation divided by net entering flux.

    Supply complex wavenumbers, real thicknesses and fractional weights in
    propagation order. The last axis indexes layers, with optional batches.
    Assume continuous u and u' and flux Im(conj(u) u'). The end may return
    energy coherently but must have nonnegative net outgoing power.
    """
    if np.iscomplexobj(length) or np.iscomplexobj(weight):
        raise ValueError("Use real thicknesses and weights")
    k, length, weight = np.broadcast_arrays(
        np.asarray(k, complex), np.asarray(length, float), np.asarray(weight, float))
    if (not k.ndim or not k.shape[-1] or not all(
            np.isfinite(x).all() for x in (k, length, weight))
            or np.any(k.real <= 0) or np.any(k.imag < 0) or np.any(length < 0)
            or np.any((weight < 0) | (weight > 1))
            or not np.all(np.any((length > 0) & (k.imag > 0), axis=-1))):
        raise ValueError("Each passive stack needs a lossy layer and weights in [0, 1]")

    # Real terminal data (up to phase) parameterize all lossless ends.
    shape = k.shape[:-1]
    u = np.zeros(shape + (2,), complex)
    du = np.zeros_like(u)
    u[..., 0] = 1
    du[..., 1] = abs(k[..., -1])
    total = np.zeros(shape + (2, 2))
    selected = np.zeros_like(total)
    for j in range(k.shape[-1]-1, -1, -1):
        q = k[..., j]
        z = q * length[..., j]
        a, b = z.imag, z.real
        t = np.exp(-a)
        phase = np.exp(-1j*b)
        # Multiply the whole solution by exp(-a) at each backward step.
        slope = du / (1j*q[..., None])
        half = 0.5*phase[..., None]
        mix = (u-slope)*np.expm1(1j*z)[..., None]
        plus = half*(2*u + mix)
        minus = half*(2*slope - mix)
        tail = (u-slope)*np.expm1(2j*z)[..., None]
        u = half*(2*u + tail)
        du = 1j*q[..., None]*half*(2*slope - tail)

        # Integrate |u|^2 in even and odd combinations of the traveling waves.
        d = np.divide(-np.expm1(-2*a), 2*a, out=np.ones_like(t), where=a > 0)
        c = t * np.sinc(b/np.pi)
        small = abs(z) < 0.01
        x, y = np.where(small, a, 0.)**2, np.where(small, b, 0.)**2
        odd = np.where(small, t*((x+y)/6 + (x*x-y*y)/120 + (x**3+y**3)/5040), d-c)
        loss = (q.real*a)[..., None, None] * (
            (d+c)[..., None, None]*_outer(plus)
            + odd[..., None, None]*_outer(minus))
        total = (t*t)[..., None, None]*total + loss
        selected = (t*t)[..., None, None]*selected + weight[..., j, None, None]*loss

    diag = np.diagonal(total, axis1=-2, axis2=-1)
    if np.any(diag <= 0) or not np.isfinite(total).all():
        raise ValueError("Unresolved total dissipation")
    scale = np.sqrt(diag)
    norm = scale[..., :, None]*scale[..., None, :]
    metric = total / norm
    if np.any(np.abs(metric[..., 0, 1]) > 1-1e-10):
        raise ValueError("Ill-conditioned dissipation metric")
    inv = np.linalg.inv(np.linalg.cholesky(metric))
    values = np.linalg.eigvalsh(inv @ (selected / norm) @ inv.swapaxes(-1, -2))
    return values[..., -1]
