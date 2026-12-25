import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import logsumexp

from methods.predictive_grid.predict import predictive_grid


def integrated(y, x, c):
    # Direct integration by generalized least squares on the supplied rows.
    w = np.linalg.inv(c)
    f = x.T @ w @ x
    r = y - x @ np.linalg.solve(f, x.T @ w @ y)
    return -.5 * (r @ w @ r + (len(y) - x.shape[1]) * np.log(2 * np.pi)
                  + np.linalg.slogdet(c)[1] + np.linalg.slogdet(f)[1])


def fixture():
    t = np.arange(15)
    x = np.column_stack([np.ones(t.size), t / 7 - 1])
    y = np.cos(t) * 2 + t / 5
    models = [(np.sin(t) * a, np.linalg.cholesky(
        rho ** abs(t[:, None] - t) + np.diag(.3 + t / 20)))
        for a, rho in [(0., 0.), (1., .7), (-.3, .96)]]
    return y, x, models, [t[:4], t[4:9], t[::2]], [.25, .25, .5]


def test_complements():
    y, x, grid, groups, p = fixture()
    fit = predictive_grid(y, x, grid, groups, p)
    mass = np.array([integrated(y - m, x, l @ l.T) for m, l in grid])
    assert_allclose(fit.log_joint, mass, rtol=0., atol=1e-11)
    for j, g in enumerate(groups):
        k = np.delete(np.arange(y.size), g)
        other = np.log(p) + [integrated((y - m)[k], x[k], l[k] @ l[k].T) for m, l in grid]
        expected = logsumexp(np.log(p) + mass) - logsumexp(other)
        assert_allclose(fit.log_scores[j], expected, rtol=0., atol=1e-11)
        assert_allclose(fit.log_training_weights[:, j], other-logsumexp(other),
                        rtol=0., atol=1e-11)


@pytest.mark.parametrize("i", [0, 1, 2])
def test_change_deleted_rows(i):
    y, x, grid, groups, p = fixture()
    first = predictive_grid(y, x, grid, groups, p)
    y[groups[i]] += 15.
    second = predictive_grid(y, x, grid, groups, p)
    assert_allclose(second.log_training_weights[:, i], first.log_training_weights[:, i],
                    rtol=0., atol=1e-11)
    assert second.log_scores[i] < first.log_scores[i] - 10


def test_single_model_and_prior():
    y, x, grid, groups, p = fixture()
    out = predictive_grid(y, x, grid[:1], groups, [1.])
    assert_allclose(out.log_scores, [v.logpdf for v in out.predictions[0]])
    with pytest.raises(ValueError, match="prior"):
        predictive_grid(y, x, grid, groups, [.1, .2, .4])
    with pytest.raises(ValueError, match="redundant"):
        predictive_grid(y, np.ones_like(x), grid, groups, p)
