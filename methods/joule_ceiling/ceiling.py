"""Local Joule dissipation for bounded current and momentum transfer."""
import numpy as np


def ceiling(ion_neutral, electron_neutral, mutual, magnetic, slip, force):
    """Maximum volume heating and maximizing unsigned transverse slip.

    Drag coefficients are force per volume per speed. Magnetic is the
    signed field times the charge density of one sign (divide by c in cgs).
    Slip limits |J| divided by charge density. Force limits the magnitude
    of the total force density transmitted to the neutral fluid.
    """
    raw = (ion_neutral, electron_neutral, mutual, magnetic, slip, force)
    if any(np.iscomplexobj(x) for x in raw):
        raise ValueError("Expected real coefficients")
    a, d, p, b, v, f = np.broadcast_arrays(*(np.asarray(x, float) for x in raw))
    if (not all(np.isfinite(x).all() for x in (a, d, p, b, v, f))
            or any(np.any(x < 0) for x in (a, d, p, v, f))
            or np.any((a == 0) & (d == 0))):
        raise ValueError("Check limits and coupling to the neutrals")
    # Choose a parallel current for a vanishing field.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        thrust = np.minimum(f, abs(b)*v)
        transverse = np.divide(thrust, abs(b), out=np.zeros_like(v), where=b != 0)
        resistance = p + a*(d/(a+d))
        power = resistance*v*v + thrust/(a+d)*thrust
    return power, transverse
