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
    actual = gray_weights(clouds, mu) @ gas_basis(source, gas, mu, w)
    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-14)
