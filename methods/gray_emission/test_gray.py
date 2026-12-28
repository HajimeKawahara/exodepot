import jax
import numpy as np
from gray import gas_basis, gray_weights

jax.config.update("jax_enable_x64", True)


def test_layer_sum():
    rng = np.random.default_rng(981)
    source = rng.random((7, 9))
    gas = rng.random(source.shape) ** 5
    clouds = np.vstack([np.zeros(7), rng.random((4, 7)), np.full(7, 500.)])
    mu, w = np.polynomial.legendre.leggauss(4)
    mu, w = (mu + 1) / 2, w / 2
    reference = np.zeros((6, 9))
    for m, weight in zip(mu, w):
        intensity = 0.
        for i in reversed(range(len(source))):
            depth = (gas[i] + clouds[:, i, None]) / m
            intensity = intensity * np.exp(-depth) - source[i] * np.expm1(-depth)
        reference += 2 * m * weight * intensity
    for cloud_top in (False, True):
        basis = gas_basis(source, gas, mu, w, cloud_top=cloud_top)
        weights = gray_weights(clouds, mu, cloud_top=cloud_top)
        np.testing.assert_allclose(weights @ basis, reference, rtol=1e-12, atol=1e-14)
        if cloud_top:
            assert np.all(basis >= 0) and np.all(weights >= 0)
            sums = weights.reshape(len(clouds), len(mu), -1).sum(-1)
            np.testing.assert_allclose(sums, 1., rtol=1e-14)


def test_thin_slab():
    # One ray with 2 mu w = 1. Include clear, gas-only and cloud-only cases.
    gas = np.array([[0., 1e-20]])
    clouds = np.array([[0.], [1e-20]])
    basis = gas_basis(np.ones_like(gas), gas, [.5], [1.], cloud_top=True)
    weights = gray_weights(clouds, [.5], cloud_top=True)
    expected = -np.expm1(-2 * (gas + clouds))
    np.testing.assert_allclose(weights @ basis, expected, rtol=1e-14, atol=0.)
