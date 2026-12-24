import numpy as np
import pytest
from mixture import conic_mixture


def test_scalar():
    for radius, cap in [(0., 1.), (1., 4.), (4., 2.)]:
        f = conic_mixture([[2]], [5], [[1]], [cap], cost=[1], radius=radius, penalty=2.)
        w = min(cap, (5 - radius) / 2)
        val = w + 2 * max(0., 5 - 2 * w - radius)
        np.testing.assert_allclose([f.weights[0], f.objective, f.lower], [w, val, val], atol=1e-8)


def test_signed_constraint():
    # Require at least 0.7 of the first component under a total size limit.
    f = conic_mixture([[0, 1]], [1], [[1, 1], [-1, 0]], [1, -.7],
                       relaxation=[0, 1], cost=[1, 0], penalty=6., batch=1)
    np.testing.assert_allclose(f.weights, [.35, .65], atol=1e-8)
    np.testing.assert_allclose(f.slack, .35, atol=1e-8)
    assert abs(f.lower - f.objective) < 1e-7


def test_dual():
    rng = np.random.default_rng(17)
    for k in range(6):
        X = rng.normal(size=(11, 140))
        y = 3 * rng.normal(size=11)
        A = rng.uniform(.1, 2, (4, 140))
        b = np.array([2., 1., .7, -.1])
        v = np.array([0, 0, 0, .5])
        A[-1] -= 1
        c = rng.uniform(-.3, 1., 140)
        pars = dict(cost=c, relaxation=v, radius=.5, penalty=3.)
        ref = conic_mixture(X, y, A, b, **pars, batch=140)
        for steps in (1, 50):
            f = conic_mixture(X, y, A, b, **pars, batch=5, steps=steps)
            w, t, val, bound, u, p = f
            assert w.min() >= 0 and p.min() >= 0 and t >= 0
            assert (A @ w - b - t * v).max() <= 1e-12
            assert np.linalg.norm(y - X @ w) <= .5 + t + 1e-12
            assert (X.T @ u - A.T @ p - c).max() <= 1e-12
            assert np.linalg.norm(u) + v @ p <= 3. + 1e-12
            np.testing.assert_allclose(val, c @ w + 3 * t)
            np.testing.assert_allclose(bound, y @ u - .5 * np.linalg.norm(u) - b @ p)
            assert bound <= ref.objective + 1e-8 and ref.lower <= val + 1e-8
            if steps > 1:
                assert abs(val - bound) < 2e-7


def test_domain():
    for a in ([], [[0]], [[-1]], [[np.inf]], [[1j]], [[1, 2]]):
        with pytest.raises(ValueError):
            conic_mixture([[1]], [1], a, [1])
    for options in (dict(relaxation=[1]), dict(penalty=0), dict(radius=-1), dict(steps=0)):
        with pytest.raises(ValueError):
            conic_mixture([[1]], [1], [[1]], [1], **options)
