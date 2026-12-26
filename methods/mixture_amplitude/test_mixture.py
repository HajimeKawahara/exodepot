import numpy as np
import pytest
from scipy.integrate import quad

from methods.gaussian_scale_path.scale_path import scale_path
from methods.uniform_amplitude.amplitude import log_average
from methods.mixture_amplitude.mixture import log_ratio


def test_independent_covariance_mixtures():
    rng = np.random.default_rng(2119)
    prior = np.array([.2, .7, .1])
    scales = np.array([0., .4, 2.])
    stats, blocks = [], []
    for size in (4, 6, 5):
        x = rng.normal(size=(size, 4))
        g, d = scale_path(x.T @ x, 2, scales)
        stats.append([g[:, 0, 1], g[:, 1, 1], np.log(prior) - .5 * (d + g[:, 0, 0])])
        covariance = np.eye(size) + scales[:, None, None]**2 * (x[:, 2:] @ x[:, 2:].T)
        blocks.append((x[:, 0], x[:, 1], covariance))

    def density(a):
        value = 1.
        for y, template, cov in blocks:
            residual = y - a * template
            value *= sum(p * np.exp(-.5 * residual @ np.linalg.solve(c, residual))
                         / np.sqrt(np.linalg.det(c)) for p, c in zip(prior, cov))
        return value

    ref = np.log(quad(lambda a: density(a) / density(0.), -.4, .8)[0] / 1.2)
    assert abs(log_ratio(*np.moveaxis(stats, 1, 0), -.4, .8) - ref) < 1.e-11


def test_one_amplitude_and_batch():
    b = np.array([[3., -2.], [-1., 4.], [0., 0.]])
    expected = log_average(b.sum(axis=-1), 2.)
    actual = log_ratio(b[..., None], 1., [[0., -np.inf], [-900., -np.inf]])
    np.testing.assert_allclose(actual, expected, atol=1.e-12, rtol=0.)
    assert abs(actual[0] - log_average(b[0], 1.).sum()) > .1
    assert abs(log_ratio(0., 0., [[1000., 999.], [-900., -1200.]])) < 1.e-12


def test_narrow_peak_needs_more_nodes():
    ref = log_average(1250., 2500.)
    assert abs(log_ratio(1250., 2500., [[0.]], order=8) - ref) > 1.
    assert abs(log_ratio(1250., 2500., [[0.]], order=128) - ref) < 1.e-10


def test_domain():
    for mass in (0., [0.], [[]], [[-np.inf]], [[np.inf]], [[0., np.nan]], [[1j]]):
        with pytest.raises(ValueError):
            log_ratio(1., 1., mass)
    for b, q, lo, hi, n in [(np.nan, 1., 0., 1., 2), (1., -1., 0., 1., 2),
                             (0., 0., 1., 0., 2), (0., 0., 0., 1., 0)]:
        with pytest.raises(ValueError):
            log_ratio(b, q, [[0.]], lo, hi, order=n)
