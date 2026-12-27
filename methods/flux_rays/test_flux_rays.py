import numpy as np
import pytest

from flux_rays import quadratic_ray_weights


def test_polynomial():
    nodes, w = np.polynomial.legendre.leggauss(4)
    mu, w = .5*(nodes+1), .5*w
    u = np.linspace(0, 1, 31)
    rays = np.stack([mu**k for k in range(3)], axis=1)
    result = quadratic_ray_weights(mu, w, u) @ ((2*mu*w)[:, None]*rays)
    np.testing.assert_allclose(result, np.stack([u**k for k in range(3)], axis=1), atol=1e-13)


def test_conservation():
    mu = np.array([.08, .21, .68, .97])
    w = np.full(4, .25)
    fit = quadratic_ray_weights(mu, w, mu)
    np.testing.assert_allclose((2*mu*w) @ fit, np.ones(4), rtol=1e-13)
    with pytest.raises(ValueError):
        quadratic_ray_weights([0., .3, .5], np.ones(3), .7)
