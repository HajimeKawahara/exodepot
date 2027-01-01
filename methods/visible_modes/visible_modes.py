"""Visibility harmonics of a rotating scalar field with quadratic limb darkening."""

import numpy as np


def visibility(theta, inclination, order, limb=(0., 0.)):
    """Return K_m = mean_alpha[max(mu, 0) L(mu) cos(m alpha)], m = 0..order.

    Colatitude theta and spin inclination are in radians. The final axis
    indexes harmonics. The local hour angle is longitude minus the central
    meridian. Multiply by pixel area and by the field outside this function.
    """
    theta = np.asarray(theta, float)
    if not np.all((0 <= theta) & (theta <= np.pi)) or not 0 <= inclination <= np.pi:
        raise ValueError("Colatitude and inclination must lie in [0, pi]")
    if not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError("Expected a nonnegative harmonic order")
    u, v = limb
    if not np.isfinite([u, v]).all():
        raise ValueError("Expected finite limb coefficients")
    a = np.cos(theta) * np.cos(inclination)
    b = np.sin(theta) * np.sin(inclination)
    b = np.where((theta == np.pi) | (inclination == np.pi), 0., b)
    # mu = a + b cos(alpha). Handle constant visibility without dividing by b.
    limit = np.where(a > 0, -1., 1.)
    np.divide(-a, b, out=limit, where=np.abs(a) < b)
    t = np.arccos(limit)[..., None] / np.pi
    coeff = t * np.sinc(t * np.arange(order + 4))
    # A full turn has only a constant term before multiplication by mu.
    np.copyto(coeff[..., 1:], 0., where=t == 1)
    out = 0.
    c0, c1, c2 = 1 - u - v, u + 2*v, -v
    for k in (c0, c1, c2):
        # Multiply by mu on the visible interval. D_{-1} = D_1.
        side = np.concatenate((coeff[..., 1:2], coeff[..., :-2]), axis=-1)
        coeff = a[..., None]*coeff[..., :-1] + b[..., None]*(side + coeff[..., 1:])/2
        out = out + k*coeff[..., :order+1]

    # On a short arc the recurrence subtracts nearly equal moments.
    short = (t[..., 0] > 0) & (t[..., 0] < .05)
    if np.any(short):
        peak = (a + b)[short, None]
        scale = 2*b[short, None]
        half = 2*np.arcsin(np.sqrt(peak / scale))
        phase = half * np.arange(order + 1)
        x, w = np.polynomial.legendre.leggauss(12)
        direct = 0.
        for s, weight in zip((1+x)/2, w/2):
            mu = peak - scale*np.sin(s*half/2)**2
            law = c0 + mu*(c1 + mu*c2)
            direct += weight*mu*law*np.cos(s*phase)
        # Use the fixed rule only through half an oscillation.
        out[short] = np.where(phase <= np.pi, direct*half/np.pi, out[short])
    return out
