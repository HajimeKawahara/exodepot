"""Compare with a conditional Gaussian and one-dimensional quadrature."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import multivariate_normal, norm

from restricted_prior import restricted_prior


def test_fixed_physical_subspace():
    # The constraint is x[2] = 0 with x[:2] expressed in base white coordinates.
    root = np.array([[1.3, .2], [-.3, .8], [0., 0.]])
    cov = np.array([[1.3, -.1, .6], [-.1, .8, .1], [.6, .1, 1.]])
    a = solve_triangular(cholesky(cov, lower=True), root, lower=True)
    z = np.random.default_rng(2027).normal(size=(200, 2))
    observed, fraction = restricted_prior(z, a)
    x = z @ root[:2].T
    conditional = cov[:2, :2] - np.outer(cov[:2, 2], cov[2, :2])/cov[2, 2]
    expected = multivariate_normal.logpdf(x, cov=conditional)
    expected -= multivariate_normal.logpdf(x, cov=root[:2] @ root[:2].T)
    np.testing.assert_allclose(observed, expected, atol=2e-13, rtol=0)
    assert 0 < fraction < 1
    q = np.linalg.qr(np.random.default_rng(2).normal(size=(2, 2)))[0]
    rotated, f = restricted_prior(z @ q, a @ q)
    np.testing.assert_allclose(rotated, observed, atol=2e-13, rtol=0)
    np.testing.assert_allclose(f, fraction, atol=2e-13, rtol=0)


@pytest.mark.parametrize("sd", [.8, 1., 1.25])
def test_overlap(sd):
    z = np.array([[-1.], [0.], [2.]])
    lw, f = restricted_prior(z, [[1/sd]])
    exact = norm.logpdf(z[:, 0], scale=sd) - norm.logpdf(z[:, 0])
    np.testing.assert_allclose(lw, exact, atol=1e-14, rtol=0)

    def integrand(x):
        return np.exp(2*norm.logpdf(x, scale=sd)-norm.logpdf(x))
    value, _ = quad(integrand, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13)
    np.testing.assert_allclose(1/value, f, atol=1e-12, rtol=0)


def test_divergent_variance_and_invalid_inputs():
    lw, f = restricted_prior([[1.]], [[.5]])
    assert np.isfinite(lw[0]) and f == 0.
    for a in ([[1., 2.]], [[1., 2.], [2., 4.]], [[0., np.nan]], [[1j, 1.]], [[1.]]):
        with pytest.raises(ValueError):
            restricted_prior([[0., 1.]], a)
