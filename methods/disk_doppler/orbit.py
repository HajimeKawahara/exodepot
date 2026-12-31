"""Body-frame quadrature and Doppler sign on an illuminated sphere."""
import numpy as np

from methods.illuminated_disk.lune import illuminated_disk


def _unit(v):
    a = np.asarray(v)
    if a.shape != (3,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("Expected a finite real three-vector")
    x = a.astype(float)
    scale = np.max(abs(x))
    if not scale:
        raise ValueError("A direction must be nonzero")
    x /= scale
    return x / np.linalg.norm(x)


def disk_velocity(star, observer, axis, order=24):
    """Return body-frame nodes and recession speed per unit equatorial speed.

    The inputs point from the center toward source, observer and spin pole.
    The disk weights include the visible projection and divide by pi.
    """
    s, z, pole = map(_unit, (star, observer, axis))
    y = np.cross(z, s)
    h = np.linalg.norm(y)
    d = illuminated_disk(np.arctan2(h, z @ s), order)
    if h == 0:
        # No unique plane of incidence at conjunction.
        y = np.cross(z, np.eye(3)[np.argmin(abs(z))])
    x = _unit(np.cross(y, z))
    n = d.normal @ np.stack((x, np.cross(z, x), z))
    return d._replace(normal=n), n @ np.cross(pole, z)
