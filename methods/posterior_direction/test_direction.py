import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import softmax
from scipy.stats import multivariate_normal, norm

from methods.posterior_direction.direction import delete_direction


def test_correlated_mixture():
    rng = np.random.default_rng(764513)
    n, d = 12, 5
    prior = rng.dirichlet(np.ones(n))
    y = rng.normal(size=d)
    rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
    u = rotation[0]
    v = rotation[1:]
    a, b, joint, training, residual, sigma = [], [], [], [], [], []
    for p in prior:
        m = rng.normal(size=d)
        x = rng.normal(size=(d, d))
        c = x @ x.T + 0.3 * np.eye(d)
        a.append(u @ np.linalg.solve(c, u))
        b.append(u @ np.linalg.solve(c, y - m))
        joint.append(np.log(p) + multivariate_normal.logpdf(y, m, c))
        # Integrate in the lower-dimensional observation space from scratch.
        cov = v @ c @ v.T
        training.append(np.log(p) + multivariate_normal.logpdf(v @ y, v @ m, cov))
        g = np.linalg.solve(cov, v @ c @ u)
        residual.append((u - g @ v) @ (y - m))
        sigma.append(np.sqrt(u @ c @ u - g @ v @ c @ u))
    result = delete_direction(b, a, np.array(joint) + 800.0)
    weights = softmax(training)
    tail = weights @ norm.cdf(residual, scale=sigma)
    assert_allclose(np.exp(result.log_weights), weights, rtol=1e-12)
    assert_allclose(result.error, weights @ residual, atol=1e-12)
    assert_allclose(np.exp(result.log_density), weights @ norm.pdf(residual, scale=sigma), rtol=1e-12)
    assert_allclose(np.exp(result.log_two_sided), 2 * min(tail, 1 - tail), rtol=1e-12)
    assert_allclose(result.ess, 1 / (weights @ weights), rtol=1e-12)
    assert_allclose(result.peak, weights.max(), rtol=1e-12)


def test_orientation_and_concentration():
    t = delete_direction([0, 20], [1, 1])
    assert t.ess == 1 and t.peak == 1
    # Equal extreme likelihoods must preserve unequal posterior masses.
    r = delete_direction([1.e9, 1.e9], [1, 1], np.log([.1, .9]))
    assert_allclose(np.exp(r.log_weights), [.1, .9])
    for sign in [1, -1]:
        r = delete_direction([sign * 50., 0.], [1, 1], [0, -np.inf])
        assert_allclose(r.log_two_sided, np.log(2.) + norm.logsf(50.))
        assert_allclose(r.log_density, norm.logpdf(50.))
        assert_allclose(r.error, sign * 50.)


def test_validation():
    for args in [([], []), ([0], [1, 1]), ([0], [0]), ([0], [1], [-np.inf]),
                 ([np.nan], [1]), ([1], [np.inf]), ([0], [1], [1, 1])]:
        with pytest.raises(ValueError):
            delete_direction(*args)
