import numpy as np
import pytest

from flux_rays import linear_ray_weights, quadratic_ray_weights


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


def test_linear_clamping_and_nodes():
    mu = np.array([.1, .3, .8])
    w = np.array([.2, .35, .45])
    rays = np.stack([1 + mu, 1 - mu], axis=1)
    flux = (2*mu*w)[:, None]*rays
    u = np.array([0., .2, .6, 1.])
    t = np.clip(u, mu[0], mu[-1])
    np.testing.assert_allclose(linear_ray_weights(mu, w, u) @ flux, np.c_[1+t, 1-t])
    np.testing.assert_allclose(linear_ray_weights(mu, w, mu) @ flux, rays)
    with pytest.raises(ValueError):
        linear_ray_weights(mu[::-1], w[::-1], .7)


def test_positive_input_with_negative_quadratic_fit():
    x, w = np.polynomial.legendre.leggauss(4)
    mu, w = (x+1)/2, w/2
    flux = 2*mu*w * mu**4
    assert quadratic_ray_weights(mu, w, .33) @ flux < 0
    u = np.linspace(0, 1, 101)
    assert np.all(linear_ray_weights(mu, w, u) @ flux > 0)
