import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from polar import slab_loss, triplet_loss

jax.config.update("jax_enable_x64", True)


def reference(t, eta, rho):
    q, u, v = rho
    M = np.eye(4) * t
    M[0, 1:] = M[1:, 0] = eta
    M[1:, 1:] += np.array([[0, v, -u], [-v, 0, q], [u, -q, 0]])
    return 1 - expm(-M)[0, 0]


def test_direct_matrix():
    rng = np.random.default_rng(14)
    scales = np.logspace(-6, 2, 120)[:, None]
    eta = rng.normal(size=(120, 3)) * scales
    rho = rng.normal(size=eta.shape) * scales[::-1]
    t = 1.1 * np.linalg.norm(eta, axis=1)
    expected = [reference(*p) for p in zip(t, eta, rho)]
    assert_allclose(jax.jit(slab_loss)(t, eta, rho), expected, atol=2e-13)


def test_isotropic_and_opaque():
    z = np.zeros(3)
    for tau in (0.0, 1e-15, 1.0, 1e4):
        assert_allclose(slab_loss(tau, z, z), -np.expm1(-tau), atol=1e-29)
    assert_allclose(slab_loss(1e4, [1e4, 0, 0], [20.0, 0, 0]), 0.5)
    with pytest.raises(ValueError):
        slab_loss(1, [1, 2], z)


def test_crossing_and_derivative():
    f = lambda x: slab_loss(2.0, jnp.array([x, 0, 0]), jnp.array([0, 1, 0]))
    for x in (0.0, 0.98, 1.0, 1.02, 1.4):
        def g(u):
            return reference(2.0, [u, 0, 0], [0, 1, 0])

        assert_allclose(f(x), g(x), atol=1e-14)
        assert_allclose(jax.grad(f)(x), (g(x + 1e-5) - g(x - 1e-5)) / 2e-5, atol=1e-9)


def test_triplet_axes():
    p, b, r = 0.4 + 1j, 1.1 - 0.3j, 0.3 - 0.5j
    for mu in (-1.0, 1.0):
        assert_allclose(triplet_loss(p, b, r, mu), 1 - np.mean(np.exp([-1.1, -0.3])))
    assert_allclose(triplet_loss(p, b, r, 0.0), 1 - np.mean(np.exp([-0.4, -0.7])))
    for mu in (-0.5, 0.0, 0.5):
        assert_allclose(triplet_loss(p, p, p, mu), -np.expm1(-0.4))
        assert_allclose(triplet_loss(p, b, r, mu), triplet_loss(p, r, b, mu))
