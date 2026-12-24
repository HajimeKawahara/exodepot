import numpy as np
from scipy.optimize import lsq_linear
import pytest
from maximin import maximize


def test_crossing():
    # min(2x-x²,4x-4x²) reaches 8/9 at 2/3.
    cases = [([1.], [[1.]]), ([1.], [[2.]])]
    for a, z in [(None, 2./3.), ([[3.]], 1./3.)]:
        x, g, b = maximize(cases, [-2.], [1.], a)
        np.testing.assert_allclose([*x, min(g), b], [z, 2*z-z*z, 2*z-z*z], atol=2.e-9)


def test_box():
    rng = np.random.default_rng(38)
    for _ in range(30):
        a = rng.normal(size=(8, 4))
        e = rng.normal(size=8)
        lo = -rng.random(4)
        hi = rng.random(4)
        x, g, b = maximize([(e, a)], lo, hi)
        r = lsq_linear(a, e, bounds=(lo, hi), method='bvls')
        v = e@e-2.*r.cost
        assert abs(v-g[0]) < 1.e-8 and v-1.e-9 <= b <= v+2.e-5


def test_polytope():
    rng = np.random.default_rng(85)
    for _ in range(20):
        cases = [(rng.normal(size=n), rng.normal(size=(n, 3))) for n in (5, 6, 9)]
        A = rng.normal(size=(7, 3))*4.
        x, g, b = maximize(cases, [-1., 0., 0.], [1., 1., 0.], A)
        assert max(A@x) < 1.+1.e-12 and x[2] == 0. and x[1] >= 0.
        np.testing.assert_allclose(g, [e@e-np.linalg.norm(e-M@x)**2 for e, M in cases], atol=1.e-12)
        assert -1.e-9 < b-min(g) < 2.e-5


def test_degenerate():
    x, g, b = maximize([([1.], [[1.]]), ([-1.], [[1.]])], [-1.], [1.])
    np.testing.assert_allclose([*x, *g, b], 0., atol=1.e-10)
    for c in [[], [([1.], [[1., 2.]])], [([1.], [[np.inf]])]]:
        with pytest.raises(ValueError):
            maximize(c, [-1.], [1.])
    with pytest.raises(ValueError):
        maximize([([2.], [[1.]])], [1.], [2.])
