import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import linprog

from rise import envelopes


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
