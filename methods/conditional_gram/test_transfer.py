import numpy as np
import pytest

from transfer import predict


def matrices():
    a, b = (np.random.default_rng(i).normal(size=(i, 9)) for i in (30, 14))
    a[:, 1] = 0.0
    for x in (a, b):
        x[:, -1] = x[:, -2]
    return a, b


def test_predictive_distribution():
    a, b = matrices()
    for s in (0.02, 1.0, 4.0):
        r = predict(a.T @ a, b.T @ b, 3, s)
        d = a[:, 3:]
        c = np.eye(len(a)) + s**2 * d @ d.T
        u = s**2 * b[:, 3:] @ d.T
        cov = np.eye(len(b)) + s**2 * b[:, 3:] @ b[:, 3:].T - u @ np.linalg.solve(c, u.T)
        e = b[:, :3] - u @ np.linalg.solve(c, a[:, :3])
        for x, y in ((r.gram, e.T @ np.linalg.solve(cov, e)),
                     (r.logdet, np.linalg.slogdet(cov)[1]), (r.plugin, e.T @ e),
                     (b[:, 3:] @ r.mean, b[:, :3] - e)):
            np.testing.assert_allclose(x, y, atol=3e-10, rtol=0.)
        np.testing.assert_array_equal(r.mean[:, 1], 0.)


def test_injection():
    a, b = matrices()
    r = predict(a.T @ a, b.T @ b, 3)
    a[:, 0] += a[:, 2]
    b[:, 0] += b[:, 2]
    q = predict(a.T @ a, b.T @ b, 3)
    np.testing.assert_allclose(q.mean[:, 0], r.mean[:, 0] + r.mean[:, 2], atol=1e-12)
    np.testing.assert_allclose(q.gram[0, 2], r.gram[0, 2] + r.gram[2, 2], atol=1e-12)


def test_zero():
    a, b = matrices()
    r = predict(a.T @ a, b.T @ b, 3, 0.)
    assert r.logdet == 0.
    np.testing.assert_array_equal(r.mean, 0.)
    np.testing.assert_allclose(r.gram, b[:, :3].T @ b[:, :3], atol=1e-12)


def test_bad_inputs():
    m = np.eye(3)
    for g, t, k, s in [(m, m, 0, 1.), (m, m, 3, 1.), (m, -m, 1, 1.), (m, m.T[:2], 1, 0.),
                        (m, np.eye(4), 1, 1.), (m, np.tri(3), 2, 1.), (m, m, 1, -1.)]:
        with pytest.raises(ValueError):
            predict(g, t, k, s)
