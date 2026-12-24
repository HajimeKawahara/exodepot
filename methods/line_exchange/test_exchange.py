import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad

from methods.line_exchange.exchange import line_changes


def test_resolved_sign_change():
    with jax.enable_x64():
        for incoming, source, reference in [(4., 1., 3.), (1., 4., 2.), (2., 4., 2.)]:
            for tau in (1e-8, 0.04, 0.07, 0.7, 45.):
                g, l = line_changes(incoming, source, reference, tau, tau / 4)
                def integrand(t):
                    return (reference - source - (incoming - source) * np.exp(-t)) / 4
                for sign, actual in [(1, g), (-1, l)]:
                    expected = quad(lambda t: max(sign * integrand(t), 0), 0, tau,
                                    points=[np.log(1.5)] if tau > np.log(1.5) else None,
                                    epsabs=1e-13, epsrel=1e-13)[0]
                    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)


def test_subdivision_and_broadcast():
    with jax.enable_x64():
        rng = np.random.default_rng(51)
        inc, src, line = rng.uniform(0, 2, (3, 91))
        tau = np.geomspace(1e-12, 100., 20)[:, None]
        frac = rng.uniform(size=91)
        calc = jax.jit(line_changes)
        both = np.asarray(calc(inc, src, line, tau, frac * tau))
        half = np.asarray(calc(inc, src, line, tau / 2, frac * tau / 2))
        middle = src + (inc - src) * np.exp(-tau / 2)
        end = np.asarray(calc(middle, src, line, tau / 2, frac * tau / 2))
        assert (both >= 0).all()
        np.testing.assert_allclose(both, half + end, rtol=1e-11, atol=1e-13)


def test_limits_and_total_change():
    with jax.enable_x64():
        tau = jnp.array([0., 1e-12, 0.02, 1., 1e6])
        g, l = line_changes(3., 1., 1., tau, tau)
        np.testing.assert_allclose(l, -2 * np.expm1(-tau), rtol=1e-13)
        np.testing.assert_array_equal(g, 0)
        np.testing.assert_array_equal(line_changes(2., 1., 4., tau, 0.), 0)


def test_invalid_depths():
    a = jnp.array([-1., 3., np.nan, 5.])
    depth = jnp.array([1., 2., 1., np.inf])
    assert np.isnan(line_changes(1., 2., 1., depth, a)).all()
