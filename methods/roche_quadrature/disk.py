"""Area quadrature on the sky projection of a rigidly rotating Roche star."""
import numpy as np

from methods.roche_limb.limb import tangent


def disk(spin, rotation, radial=32, normals=128):
    """Return flattened sky x, y, area/pi in equatorial radius units.

    Check convergence of the requested integral with both orders.
    The weights sum to the projected area divided by pi.
    """
    for n, low in ((radial, 1), (normals, 16)):
        if not isinstance(n, (int, np.integer)) or n < low:
            raise ValueError("Expected radial >= 1 and normals >= 16.")
    a = 2 * np.pi * np.arange(normals) / normals
    xy = tangent(a, spin, rotation)[:, :2]
    # Differentiate the smooth periodic limb with respect to normal angle.
    modes = np.fft.fftfreq(normals, d=1 / normals)
    coeff = np.fft.fft(xy, axis=0)
    grad = np.fft.ifft(1j * modes[:, None] * coeff, axis=0).real
    det = xy[:, 0] * grad[:, 1] - xy[:, 1] * grad[:, 0]
    if np.min(det) <= 0:
        raise ValueError("Nonpositive Jacobian. Increase normals.")
    z, w = np.polynomial.legendre.leggauss(radial)
    t = np.pi / 4 * (z + 1)
    r = np.sin(t)
    weights = (w * r * np.cos(t) * np.pi / 2)[:, None] * det / normals
    return (np.outer(r, xy[:, 0]).ravel(), np.outer(r, xy[:, 1]).ravel(),
            weights.ravel())
