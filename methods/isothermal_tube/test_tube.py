import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from tube import log_mach


def test_branches():
    x = np.r_[-np.geomspace(1e-3, 20, 300), np.geomspace(1e-3, 20, 300)]
    ref = [brentq(lambda z: .5*np.expm1(2*z)-z-s*s, *sorted([0., -410. if s < 0 else 5.])) for s in x]
    with jax.enable_x64(True):
        np.testing.assert_allclose(jax.jit(log_mach)(x), ref, atol=1e-12, rtol=1e-13)


def test_sonic_point():
    with jax.enable_x64(True):
        s = jnp.array([-1e-8, 0., 1e-8])
        z, dz = jax.jvp(log_mach, (s,), (jnp.ones_like(s),))
        np.testing.assert_allclose(z, s-s*s/3, atol=1e-22, rtol=0.)
        np.testing.assert_allclose(dz, 1-2*s/3, atol=1e-15, rtol=0.)


def test_implicit_slope():
    with jax.enable_x64(True):
        for x in (-3., -.12, .1, 4.):
            h = 1e-5
            ref = (log_mach(x+h)-log_mach(x-h))/(2*h)
            np.testing.assert_allclose(jax.grad(log_mach)(x), ref, rtol=1e-8)


def test_spherical_critical_solution():
    # Isothermal Parker wind at radii r in units of the sonic radius.
    with jax.enable_x64(True):
        r = np.geomspace(.2, 10., 100)
        s = np.sign(r-1)*np.sqrt(2*(np.log(r)+1/r-1))
        m = np.exp(log_mach(s))
        rho = 1/(r*r*m)
        np.testing.assert_allclose(.5*m*m + np.log(rho) - 2/r, -1.5, atol=1e-12, rtol=0)
        assert np.all(np.diff(m) > 0)
