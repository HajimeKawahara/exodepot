"""Continuous return flow preserving the monopole pressure drops of spherical shells."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from methods.meridional_acceleration.cell import Motion, motion
from methods.shaped_overturning.projection import radial_factor


def _product(left, right):
    return np.stack([np.convolve(a, b) for a, b in zip(left.T, right.T)], axis=1)


def _value(poly, index, t):
    v = poly[-1, index]
    for row in poly[-2::-1]:
        v = v * t + row[index]
    return v


def _derivative(poly):
    return np.arange(1, len(poly))[:, None] * poly[1:]


class ContinuousFlow:
    """Density and meridional return on an increasing radius mesh.

    Input density is the effective constant density of each shell for
    dP/dr = -GM rho/r^2. Input polar speed is a profile at the faces,
    prior to subtracting the unique constant that seals both boundaries.
    """

    def __init__(self, radius, density, speed):
        args = radius, density, speed
        if any(np.iscomplexobj(v) for v in args):
            raise ValueError("Expected real arguments.")
        r, rho, u = [np.array(v, dtype=float) for v in args]
        if (r.ndim != 1 or len(r) < 2 or rho.shape != (len(r)-1,) or u.shape != r.shape
                or not all(np.isfinite(v).all() for v in (r, rho, u))
                or (rho <= 0).any() or (r <= 0).any() or (np.diff(r) <= 0).any()):
            raise ValueError("Check the increasing positive mesh, densities and face speeds.")
        self.r = r
        width = self.width = np.diff(r)
        # Reconstruct D=rho/r^2 in quadratic Bernstein form.
        mean = rho / r[:-1] / r[1:]
        slope = np.diff(np.log(mean)) / (width[:-1] + width[1:])
        shift = width * np.r_[slope, slope[-1:]] if len(slope) else np.zeros_like(width)
        face = np.r_[mean[0] * np.exp(-shift[0]), mean * np.exp(shift)]
        mid = 3 * mean - face[:-1] - face[1:]
        if not np.isfinite(mid).all() or (mid <= 0).any() or (face <= 0).any():
            raise ValueError("Refine the mesh for a positive density reconstruction.")
        self.D = np.stack([face[:-1], 2*(mid-face[:-1]), face[:-1]-2*mid+face[1:]])
        self.dD = _derivative(self.D)
        # PCHIP in fractional shell coordinates.
        self.U = PchipInterpolator(r, u-u[0]).c[::-1] * width**np.arange(4)[:, None]
        self.dU = _derivative(self.U)
        weight = self.D
        for _ in range(3):
            weight = _product(weight, np.stack([r[:-1], width]))

        def integral(c):
            return 2 * width * c / np.arange(1, len(c)+1)[:, None]

        shift = integral(_product(weight, self.U)).sum() / integral(weight).sum()
        self.offset = shift + u[0]
        self.U[0] -= shift
        terms = integral(_product(weight, self.U))
        self.flux = np.r_[np.cumsum(terms.sum(0)[::-1])[::-1], 0.]
        self.F = np.vstack([self.flux[:-1], -terms])
        if not all(np.isfinite(v).all() for v in (self.F, self.U)):
            raise ArithmeticError("Rescale the mesh, density or speed.")

    def _at(self, r):
        if np.iscomplexobj(r):
            raise ValueError("Expected real radii.")
        r = np.asarray(r, float)
        if not np.isfinite(r).all() or np.any((r < self.r[0]) | (r > self.r[-1])):
            raise ValueError("Query outside the flow.")
        i = np.searchsorted(self.r[1:], r)
        w = self.width[i]
        t = (r-self.r[i]) / w
        D = _value(self.D, i, t)
        u = _value(self.U, i, t)
        a = _value(self.F, i, t) / (D * r**4)
        if not np.isfinite(a).all() or np.any(D <= 0.):
            raise ArithmeticError("Rescale the flow or refine the mesh.")
        return r, i, w, t, D, a, u

    def state(self, radius):
        """Return density, radial amplitude and polar amplitude."""
        r, _, _, _, D, a, u = self._at(radius)
        return D*r*r, a, u

    def motion(self, radius, mu, weight, derivative, second):
        """Include radial shear and stratification in the material acceleration."""
        r, i, w, t, D, a, u = self._at(radius)
        mu, weight, derivative = map(np.asarray, (mu, weight, derivative))
        v = motion(r, mu, u, (u+a)*r**2, weight, derivative, second)
        dlog = 2./r + _value(self.dD, i, t)/(w*D)
        shear = _value(self.dU, i, t)/w
        sin = np.sqrt((1.-mu)*(1.+mu))
        out = Motion(a*radial_factor(mu, weight, derivative),
                     v.polar, v.radial_acceleration - v.radial**2*dlog,
                     v.polar_acceleration + v.radial*shear*sin*weight)
        if not all(np.isfinite(q).all() for q in out):
            raise ArithmeticError("Rescale the flow or refine the mesh.")
        return out
