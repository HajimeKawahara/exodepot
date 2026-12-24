import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import linprog

from rise import backlit, envelopes


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def test_extrema():
    # P = exp(-x) - exp(-2x) has one positive maximum at log(2).
    t = np.linspace(0., 3., 901)
    p = lambda x: np.exp(-x) - np.exp(-2.*x)
    target = p(np.minimum(t[1:], np.log(2.)))
    a, b, c, e = np.asarray(envelopes([[1., -1.], [-1., 1.]], [2., 1.], t))
    for lo, hi, ref in [(a[0], b[0], target), (a[1], b[1], 0.),
                        (c[0], e[0], target), (c[1], e[1], target - p(t[1:]))]:
        assert np.min(ref-lo) >= -1.e-13
        assert np.min(hi-ref) >= -1.e-13
        assert np.max(hi-lo) < 3.e-5


def test_rise_linear_program():
    rng = np.random.default_rng(20)
    n = 15
    t = np.r_[0., np.geomspace(.001, 60., n)]
    i, j = np.triu_indices(n, 1)
    pairs = np.eye(n)[j] - np.eye(n)[i]
    shape = rng.uniform(0., 2., 8)
    w = rng.normal(size=(12, len(shape)))
    matrix = -np.diff(np.exp(-np.outer(shape, t)))
    a, b, c, e = np.asarray(envelopes(w, shape, t))[..., -1]
    for d in (0., .1, .7, 1.):
        for k, row in enumerate(w @ matrix):
            result = linprog(-row, pairs, np.full(len(pairs), d), bounds=(0., 1.))
            assert result.success
            assert abs(-result.fun - ((1.-d)*a[k] + d*c[k])) < 1.e-8
            assert -result.fun <= (1.-d)*b[k] + d*e[k] + 1.e-8


def test_batch_and_domain():
    f = jnp.array([[1., 0.], [0., 0.], [1., -.2]])
    w = jnp.array([[1., 4.], [1., jnp.inf]])
    fn = jax.jit(jax.vmap(envelopes, in_axes=(None, 0, None)))
    a = np.asarray(fn(w, f, jnp.array([0., 1., 4.])))
    assert a.shape == (4, 3, 2, 2)
    np.testing.assert_allclose(a[0, 0, 0], -np.expm1([-1., -4.]), rtol=1.e-12)
    assert np.all(a[:, 1, 0] == 0.)
    assert np.isnan(a[:, 2]).all() and np.isnan(a[:, :, 1]).all()
    assert np.isnan(envelopes([1.], [1.], [0., 2., 2.])).all()
    with pytest.raises(ValueError):
        envelopes([1.], [1., 2.], [0., 1.])
    with pytest.raises(ValueError):
        envelopes([1.], [1.], [1.])


def test_common_depth():
    t = np.linspace(0., 4., 1601)
    w, a = np.array([0., 1., -1.]), np.array([1., -1., 0.])
    # The loss term peaks before the emission. Their sum at a common
    # knot peaks between those two individual maxima.
    lo, hi = backlit(w, a, [4., 2., 1.], t, 1., 0., 1.)
    x = np.minimum(t[1:], np.log(4.)/3.)
    ref = np.exp(-x)-np.exp(-4.*x)
    assert np.min(ref-lo) >= -1.e-12 and np.min(hi-ref) >= -1.e-12
    assert np.max(hi-lo) < .0015
    assert hi[-1] < .48

    lo, hi = backlit(w, -w, [4., 2., 1.], t, 1., 0., 0.)
    l, h, _, _ = envelopes(w, [4., 2., 1.], t)
    np.testing.assert_allclose([l, h], [lo, hi])
    assert np.isnan(backlit(w, -w, [1., 1., 1.], t, 1., 2., 0.)).all()


def test_joint_programs():
    rng = np.random.default_rng(17)
    f = np.array([0., .1, .2, 1., 1.5])
    t = np.r_[0., np.geomspace(.02, 16., 8)]
    w, a = rng.normal(size=(2, 4, len(f)))
    s, d, b = 1.2, .4, .7
    lo, hi = np.asarray(jax.jit(backlit)(w, a, f, t, s, d, b))
    p = -np.expm1(-np.outer(f, t))
    for row in range(len(w)):
        best = 0.
        for n in range(1, len(t)):
            i, j = np.triu_indices(n, 1)
            pairs = np.eye(n+1)[j] - np.eye(n+1)[i]
            value = np.r_[w[row] @ np.diff(p[:, :n+1]), a[row] @ p[:, n]]
            fit = linprog(-value, pairs, np.full(len(i), d),
                          bounds=[(0., s)]*n + [(0., b)])
            assert fit.success
            best = max(best, -fit.fun)
            assert abs(best-lo[row, n-1]) < 1.e-10
            assert best <= hi[row, n-1]+1.e-10
