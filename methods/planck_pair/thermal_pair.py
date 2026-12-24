"""Linear support of two normalized Planck intensities at one temperature."""

import jax
import jax.numpy as jnp
import numpy as np
from exojax.rt.planck import piB
from exojax.utils.constants import hcperk


def color(x, nu, top):
    """Higher intensity given the lower one, both divided by their maxima.

    Inputs are low brightness x in [0, 1], increasing wavenumbers in
    inverse cm and a positive maximum temperature in K.
    """
    x = jnp.asarray(x, float)
    a = hcperk * nu[0]
    T = a / jnp.log1p(jnp.expm1(a / top) / jnp.where(x > 0., x, 1.))
    return jnp.where(x > 0., piB(T, nu[1]) / piB(top, nu[1]), 0.)


@jax.jit
def _solve(nu, top, a, b):
    def value(x):
        return jax.jvp(lambda u: color(u, nu, top), (x,), (jnp.ones_like(x),))

    def step(i, interval):
        left, right = interval
        x = .5 * (left + right)
        _, slope = value(x)
        rise = a + b * slope > 0.
        return jnp.where(rise, x, left), jnp.where(rise, right, x)

    lo, hi = jax.lax.fori_loop(0, 43, step, (jnp.zeros_like(a), jnp.ones_like(a)))
    # Convex color implies an endpoint for b >= 0 and a concave
    # objective with a monotone derivative otherwise.
    x = .5 * (lo + hi)
    y, slope = value(x)
    gain = a * x + b * y
    endpoint = (a + b > 0.).astype(float)
    best = jnp.maximum(0., a + b)
    use = (b < 0.) & (gain > best)
    tangent = gain + abs(a + b * slope) * .5 * (hi - lo)
    upper = jnp.where(b < 0., jnp.maximum(tangent, best), best)
    return jnp.where(use, x, endpoint), jnp.where(use, y, endpoint), jnp.where(use, gain, best), upper


def support(nu, top, low_weight, high_weight):
    """Bracket max(a*x + b*y) for T from zero to top at two wavenumbers.

    Weights on normalized intensities broadcast. Return the two feasible
    intensities, attained objective and tangent ceiling, all dimensionless.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Enable float64 for the bisection.")
    args = nu, top, low_weight, high_weight
    if any(np.iscomplexobj(q) or not np.all(np.isfinite(q)) for q in args):
        raise ValueError("Inputs must be real and finite.")
    v = np.asarray(nu, float)
    if v.shape != (2,) or not 0. < v[0] < v[1] or np.ndim(top) or top <= 0.:
        raise ValueError("Use two increasing positive wavenumbers and a positive temperature.")
    if not 1.e-5 <= hcperk * v[0] / top < hcperk * v[1] / top <= 100.:
        raise ValueError("Check the exponents and units.")
    a, b = np.broadcast_arrays(*[np.asarray(w, float) for w in args[2:]])
    return _solve(v, float(top), a, b)
