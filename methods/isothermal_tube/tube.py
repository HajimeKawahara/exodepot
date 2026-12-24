"""Isothermal nozzle flow in a potential, using a signed throat coordinate."""

import jax
import jax.numpy as jnp


@jax.custom_jvp
def log_mach(s):
    """Invert (M**2 - 1)/2 - ln M = s**2 for ln M. Positive s is supersonic."""
    s = jnp.asarray(s)
    small = abs(s) < 1e-4
    x = jnp.where(small, 1., s)
    # Start above the desired magnitude on each convex branch.
    z = jnp.where(x < 0, -x*x - jnp.minimum(abs(x), .5),
                  jnp.log1p(jnp.sqrt(2.)*abs(x)))

    def refine(_, u):
        y = jnp.expm1(2*u)
        return u - (.5*y - u - x*x) / y

    z = jax.lax.fori_loop(0, 7, refine, z)
    return jnp.where(small, s*(1 + s*(-1/3 + s*(1/9 - 4*s/135))), z)


@log_mach.defjvp
def _derivative(primals, tangents):
    s, = primals
    ds, = tangents
    z = log_mach(s)
    small = abs(s) < 1e-4
    slope = 2*s / jnp.where(small, 1., jnp.expm1(2*z))
    return z, ds*jnp.where(small, 1 + s*(-2/3 + s*(1/3 - 16*s/135)), slope)
