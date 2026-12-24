import jax
import numpy as np
from scipy.optimize import linprog

from priced import priced

jax.config.update("jax_enable_x64", True)


def test_single_frequency_exact_maximum():
    # A constant source is optimal up to the point where the cost wins.
    times = np.linspace(0., 5., 1501)
    h = np.array([.15, .35, .9, 1.])
    p = .21
    x = np.maximum(0., -np.log(h+p))
    exact = -np.expm1(-x) - (h+p)*x
    lo, hi = jax.jit(priced)(np.array([1.]), np.array([-1.]), np.array([1.]),
                              times, 1., 0., .4, h, p)
    assert np.all(lo <= exact + 1.e-12) and np.all(hi >= exact - 1.e-12)
    assert np.max(hi-lo) < .004


def test_shared_terminal_depth_against_linear_programs():
    rng = np.random.default_rng(2)
    t = np.linspace(0., 4., 10)
    f = rng.uniform(.02, 1.3, 7)
    w, a = rng.normal(size=(2, 9, len(f)))
    h, p = rng.uniform(0., .2, (2, len(w)))
    d = np.linspace(0., 1., len(w))
    lo, hi = priced(w, a, f, t, 1., d, .4, h, p)
    opacity = -np.expm1(-t[:, None]*f)
    for i in range(len(w)):
        best = 0.
        for j in range(1, len(t)):
            radiance = np.diff(opacity[:j+1], axis=0) @ w[i] - p[i]*np.diff(t[:j+1])
            l, r = np.triu_indices(j, 1)
            order = np.eye(j)[r] - np.eye(j)[l]
            opt = linprog(-radiance, order, np.full(len(l), d[i]), bounds=(0., 1.))
            assert opt.success
            best = max(best, -opt.fun + .4*max(0., a[i] @ opacity[j]) - h[i]*t[j])
        assert lo[i] <= best+1.e-9 and best <= hi[i]+1.e-9


def test_free_and_invalid_costs():
    z = np.array([1., .2])
    for h, p in [(0., 0.), (-1., .2), (1., np.inf)]:
        lo, hi = priced(z, z, z, [0., .6, 3.], 1., .25, 0., h, p)
        if h == p == 0.:
            np.testing.assert_allclose(lo, z @ -np.expm1(-3.*z))
        else:
            assert np.isnan(lo) and np.isnan(hi)
