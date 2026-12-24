"""Circular harmonics of real periodic vectors with two transverse components."""
import numpy as np


def analyze(samples):
    """Return mean and positive harmonics in the (+, -) circular basis.

    The two trailing axes of samples are component and uniform phase.
    For odd N, samples at 2 pi j / N represent a periodic trigonometric
    interpolant with harmonics 1 through (N - 1) / 2. The squared modulus
    of each circular coefficient is its contribution to mean square.
    """
    a = np.asarray(samples)
    if (a.ndim < 2 or a.shape[-2] != 2 or a.shape[-1] < 3
            or a.shape[-1] % 2 == 0 or np.iscomplexobj(a)
            or not np.isfinite(a).all()):
        raise ValueError("Expected two finite real components on an odd phase grid")
    c = np.fft.rfft(a, norm="forward")
    x, y = c[..., 0, 1:], c[..., 1, 1:]
    return c[..., 0].real, np.stack((x + 1j*y, x - 1j*y), axis=-2)


def synthesize(mean, circular, size=None):
    """Synthesize both real components after any complex circular response.

    Mean has final axis 2. Circular has final axes (2, harmonics).
    Leading dimensions broadcast. The output may be oversampled.
    """
    m, z = np.asarray(mean), np.asarray(circular)
    if (m.shape[-1:] != (2,) or np.iscomplexobj(m) or not np.isfinite(m).all()
            or z.ndim < 2 or z.shape[-2] != 2 or not z.shape[-1]
            or not np.isfinite(z).all()):
        raise ValueError("Expected finite real mean and finite circular harmonics")
    minimum = 2*z.shape[-1] + 1
    if size is None:
        size = minimum
    if not isinstance(size, (int, np.integer)) or size < minimum:
        raise ValueError("Output grid cannot resolve the harmonics")
    p, n = z[..., 0, :], z[..., 1, :]
    xy = np.stack((0.5*(p + n), -0.5j*(p - n)), axis=-2)
    return m[..., None] + np.fft.irfft(
        np.pad(xy, [(0, 0)]*(xy.ndim - 1) + [(1, 0)]), n=size, norm="forward"
    )
