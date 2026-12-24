"""Transverse sidebands of one driven plane shear in reduced MHD."""
import operator
import numpy as np


def generator(n, alpha, beta, delta, omega, alfven, shear, magnetic,
              viscosity=0., resistivity=0., parallel=0.):
    """Return the temporal generator in an orthonormal Elsasser basis.

    The carrier is along y, with phase k*x + l*z - omega*t. Supply
    k times the complex RMS velocity and magnetic velocity as shear and
    magnetic. alfven = l*v_A. Viscosity and resistivity are rates at k.
    The optional parallel rate damps the magnetic variable at l.
    Mode j has wavevector ((alpha+j)*k, beta*k, (delta+j)*l).
    Order the two signs as all plus followed by all minus.
    """
    n = operator.index(n)
    rates = (viscosity, resistivity, parallel)
    real = np.asarray([alpha, beta, delta, omega, alfven, *rates])
    if (n < 0 or real.ndim != 1 or np.iscomplexobj(real)
            or np.ndim(shear) or np.ndim(magnetic) or not np.isfinite(real).all()
            or not np.isfinite([shear, magnetic]).all()
            or min(rates) < 0):
        raise ValueError("Expected finite scalars and nonnegative damping")
    j = np.arange(-n, n+1)
    x, z = j+alpha, j+delta
    h = np.hypot(x, beta)
    if np.any(h == 0):
        raise ValueError("A mode has no perpendicular wavevector")
    ex, ey = -beta/h, x/h
    p = np.arange(len(j))
    m = np.zeros((2, len(j), 2, len(j)), complex)
    du = viscosity*h*h
    db = resistivity*h*h + parallel*z*z
    for row, sign in enumerate((1, -1)):
        m[row, p, row, p] = 1j*(j*omega+sign*z*alfven)-.5*(du+db)
        m[row, p, 1-row, p] = .5*(db-du)
        for step in (-1, 1):
            a = p[1:] if step == 1 else p[:-1]
            b = a-step
            u, v = np.array([shear, magnetic], complex)/np.sqrt(2.)
            if step < 0:
                u, v = u.conjugate(), v.conjugate()
            dot = ex[a]*ex[b]+ey[a]*ey[b]
            m[row, a, row, b] = -1j*beta*(u-sign*v)*dot
            m[row, a, 1-row, b] = -1j*step*(u+sign*v)*ex[b]*ey[a]
    return m.reshape(2*len(j), -1)
