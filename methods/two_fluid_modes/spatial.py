"""Linear spatial response of a transversely sheared, partially ionized fluid."""
import operator

import numpy as np


def spatial(n, alpha, beta, s, omega, ion, neutral, magnetic, fraction,
            drag, viscous, resistive, diffusion_time, ratio=1.):
    """Return the spatial generator per unit Alfvén travel time.

    Horizontal wavevectors are k*(j+alpha, beta), |j| <= n. The time
    factor of mode j is exp((s-i*j*omega)*t). The three complex pump
    fields are k times RMS velocities. See README for the state and units.
    Arguments after omega can broadcast over layers.
    """
    n = operator.index(n)
    scalars = np.asarray([alpha, beta, omega])
    if (n < 0 or scalars.shape != (3,) or np.iscomplexobj(scalars)
            or not np.isfinite(scalars).all() or np.ndim(s) or not np.isfinite(s)):
        raise ValueError("Expected a scalar frequency and finite real wave parameters")
    fields = np.broadcast_arrays(ion, neutral, magnetic, fraction, drag, viscous,
                                 resistive, diffusion_time, ratio)
    if (any(not np.isfinite(a).all() for a in fields)
            or any(np.iscomplexobj(a) for a in fields[3:])):
        raise ValueError("Expected finite fields and real fluid parameters")
    u, v, b, x, nu, g, d, tau, f = [a[..., None, None] for a in fields]
    if (np.any((x <= 0) | (x > 1)) or np.any(nu <= 0) or np.any(f <= 0)
            or np.any(g < 0) or np.any(d < 0) or np.any(tau < 0)):
        raise ValueError("Invalid ion mass fraction, drag, diffusion or speed ratio")

    j = np.arange(-n, n+1)
    a = j+alpha
    h = np.hypot(a, beta)
    if np.any(h == 0.):
        raise ValueError("Every harmonic needs a horizontal wavevector")
    ex, ey = -beta/h, a/h
    ident = np.eye(len(j))
    q = (s-1j*omega*j)*ident

    def transport(y):
        A = np.zeros(y.shape[:-2]+ident.shape, complex)
        D = np.zeros_like(A)
        for sign in (-1, 1):
            t = np.arange(1, len(j)) if sign == 1 else np.arange(len(j)-1)
            r = t-sign
            p = -1j*(y if sign == 1 else y.conj())[..., 0]/np.sqrt(2.)
            A[..., t, r] = p*beta*(ex[t]*ex[r]+ey[t]*ey[r])
            D[..., t, r] = p*sign*ex[r]*ey[t]
        return A+D, A-D

    Li, Ti = transport(u)
    Ln, _ = transport(v)
    Lb, Tb = transport(b)
    # Eliminate the neutral velocity. The slip form avoids subtracting two
    # nearly equal velocities for strong momentum exchange.
    D = q+g*h**2*ident-Ln
    C = x*(q-Li)+(1.-x)*nu*np.linalg.solve(nu*ident+D, D)
    J = np.linalg.solve(ident+tau*C, np.concatenate([-C/f, Lb], axis=-1))
    V = np.concatenate([Tb, f*(Ti-q-d*h**2*ident)], axis=-1)+tau*f*(Tb@J)
    return np.concatenate([V, J], axis=-2)
