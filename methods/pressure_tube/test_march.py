import jax
import jax.numpy as jnp
import numpy as np
import pytest

from methods.pressure_tube.march import march


@pytest.mark.parametrize("sign", [1, -1])
def test_sonic_nozzle(sign):
    x = jnp.linspace(0., 1., 65)
    v = jnp.exp(sign * x)
    a = (v**2 - 1) / 2 - sign * x
    q, w, valid = march(a, 0*x, 2., 1., lambda i, q: 1., accelerating=sign > 0)
    assert valid
    np.testing.assert_allclose(w, v, rtol=1e-11)
    np.testing.assert_allclose(q + a + jnp.log(w), 2., atol=1e-12)


def test_variable_temperature_and_gradient():
    def solution(b):
        x = jnp.linspace(0., 1., 17)
        g = 1. + b*x
        # q = -x, u = 2 exp(x), A = 1. The pressure integral is exact.
        phi = -2*jnp.expm1(2*x) - b*x + x + .5*b*x**2
        return march(x*0, phi, 0., 2., lambda i, q: g[i], accelerating=True)
    q, v, ok = jax.jit(solution)(.5)
    assert ok
    np.testing.assert_allclose(q[-1], -1., atol=1e-12)
    np.testing.assert_allclose(v[-1], 2*np.e, atol=1e-12)
    assert abs(jax.grad(lambda b: solution(b)[0][-1])(.5)) < 1e-11


def test_polytropic_convergence():
    def error(n):
        x = jnp.linspace(0., 1., n+1)
        g = lambda i, q: jnp.exp(.5*q)
        phi = -2*jnp.expm1(2*x) - 3*jnp.expm1(-.5*x)
        q, v, ok = march(x*0, phi, 0., 2., g, accelerating=True)
        assert ok
        return abs(q[-1]+1.)
    assert 3.9 < error(16)/error(32) < 4.1


def test_invalid_bracket():
    for phi in (1., -100.):
        assert not march([0, 0], [0, phi], 0., 1., lambda i, q: 1.,
                         accelerating=True)[-1]


def test_speed_gradient():
    def end(phi):
        return march([0., 0.], jnp.array([0., phi]), 0., 2., lambda i, q: 1.,
                     accelerating=True)[1][-1]
    v = end(-.4)
    np.testing.assert_allclose(jax.grad(end)(-.4), -v/(v**2-1.), atol=1e-11)
