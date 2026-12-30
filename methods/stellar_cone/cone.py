"""Azimuth average for a uniformly bright circular source."""

import numpy as np


def _fraction(theta, radius, separation):
    # Invert the spherical law of cosines for sin(azimuth / 2)**2.
    delta = theta - separation
    a = np.sin((radius - delta) / 2) * np.sin((radius + delta) / 2)
    b = np.sin(theta) * np.sin(separation)
    regular = (theta > 0) & (theta < np.pi) & (0 < separation < np.pi)
    z = np.divide(a, b, out=np.zeros_like(a), where=regular)
    fraction = 2 / np.pi * np.arcsin(np.sqrt(np.clip(z, 0, 1)))
    return np.where(regular, fraction, np.heaviside(radius - abs(delta), 0.5))


def ring_fraction(mu, radius, separation):
    """Fraction of each polar ring inside an offset cone.

    mu is the cosine relative to the symmetry axis. Both angles are in
    radians. Integrating the result against dmu / 2 gives the dilution.
    Return half at a degenerate ring exactly on the cone boundary.
    """
    if not 0 < radius < np.pi or not 0 <= separation <= np.pi:
        raise ValueError("Invalid angular radius or separation")
    mu = np.asarray(mu, float)
    if not np.all(abs(mu) <= 1):
        raise ValueError("Ring cosine outside [-1, 1]")
    return _fraction(np.arccos(mu), radius, separation)


def cone_quadrature(radius, separation, order=16):
    """Return ring cosines and positive weights for the mean over a cone.

    The cone must be contained in the forward hemisphere. The azimuth
    fraction is included once. Use the analytic solid angle for fluxes.
    """
    if not 0 < radius <= np.pi / 2 or not 0 <= separation <= np.pi / 2 - radius:
        raise ValueError("Expected a forward cone")
    if not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("Expected quadrature order >= 2")
    x, w = np.polynomial.legendre.leggauss(order)
    lo, hi = abs(radius - separation), radius + separation
    u, v = [], []
    if separation < radius:
        d = np.sin(lo / 2) ** 2
        u.append(1 - d * (1 - x))
        v.append(d * w)
    if separation > 0:
        # Resolve the rapid coverage change near an almost tangent pole.
        n = int(np.ceil(np.log(max(lo / hi, 1e-10)) / np.log(0.25))) if lo else 1
        edges = np.geomspace(max(lo, hi * 1e-10), hi, max(1, n) + 1)
        edges[0] = lo
        for start, stop in zip(edges[:-1], edges[1:]):
            # Smooth both square-root endpoints before Gauss integration.
            half = (stop - start) / 2
            angle = x * (np.pi / 2)
            theta = start + half * (1 + np.sin(angle))
            u.append(np.cos(theta))
            v.append(half * np.pi / 2 * w * np.cos(angle) * np.sin(theta)
                     * _fraction(theta, radius, separation))
    weights = np.concatenate(v)
    if not np.all(weights > 0):
        raise ValueError("Unresolved ring quadrature")
    return np.concatenate(u), weights / weights.sum()
