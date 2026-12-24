import jax
import numpy as np
import pytest
from scipy.optimize import linprog

from layers import shifted


@pytest.mark.parametrize("independent", [False, True])
def test_optimum(independent):
    rng = np.random.default_rng(23)
    w, a = rng.normal(size=(2, 13))
    f = rng.uniform(size=25)
    t = np.r_[0., np.geomspace(.025, 32., 7)]
    s, d, b = 1.3, .35, .8
    kw = dict(attenuation=a) if independent else {}
    if not independent:
        a = -w
    with jax.enable_x64():
        value, end, source, bg = map(np.asarray, jax.jit(shifted)(w, f, t, s, d, b, **kw))
    assert np.all((source >= 0.) & (source <= s))
    assert np.max(source-np.minimum.accumulate(source, axis=1)) <= d+1.e-14
    m = (len(f)-len(w))//2
    for i, k in enumerate(range(-m, m+1)):
        g = f[m-k:m-k+len(w)]
        p = -np.expm1(-t[:, None]*g)
        line = np.diff(p, axis=0) @ w
        loss = p @ a
        assert np.all(source[i, end[i]:] == 0.)
        score = source[i] @ line + bg[i]*loss[end[i]]
        assert abs(score-value[i]) < 1.e-12
        best = 0.
        for n in range(1, len(t)):
            u, v = np.triu_indices(n, 1)
            A = np.eye(n+1)[v] - np.eye(n+1)[u]
            fit = linprog(-np.r_[line[:n], loss[n]], A, np.full(len(u), d),
                          bounds=[(0., s)]*n+[(0., b)])
            assert fit.success
            best = max(best, -fit.fun)
        assert abs(value[i]-best) < 1.e-9


def test_limits():
    with jax.enable_x64():
        def run(f):
            return shifted([1.], f, [0., 1.], 1., 0.)
        value, end, _, _ = jax.vmap(run)(np.array([[0.], [1.], [-1.]]))
        np.testing.assert_allclose(value[:2, 0], [0., 1.-np.exp(-1.)], atol=1.e-13)
        assert np.isnan(value[2, 0]) and end[2, 0] == -1
        with pytest.raises(ValueError):
            run([1., 1.])
