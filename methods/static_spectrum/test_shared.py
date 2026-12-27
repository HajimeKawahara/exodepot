import numpy as np
import pytest

from shared import SharedSpectrum


@pytest.mark.parametrize("correlated", [False, True])
def test_dense(correlated):
    rng = np.random.default_rng(4425)
    w = np.array([.3, -1., .9, 1.3])
    e = np.eye(7)
    if correlated:
        b = rng.normal(size=(7, 4))
        e += b @ b.T
    a = rng.normal(size=(7, 2))
    h = a @ a.T
    model = SharedSpectrum(w, h, e if correlated else None)
    full = np.kron(np.eye(4), e) + np.kron(np.outer(w, w), h)
    x = rng.normal(size=(4, 7, 3))
    flat = x.reshape(28, -1)
    reference = np.linalg.solve(full, flat)
    z = model.apply(x, whiten=True).reshape(28, -1)
    np.testing.assert_allclose(z.T @ z, flat.T @ reference, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(model.apply(x).reshape(28, -1), reference, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(model.logdet, np.linalg.slogdet(full)[1], atol=1e-11)
    np.testing.assert_allclose(model.apply(x[..., 0]).ravel(), reference[:, 0], atol=1e-11)


def test_contrasts_unchanged():
    x = np.arange(15.).reshape(3, 5) - 7
    model = SharedSpectrum(np.ones(3), np.eye(5) * 2)
    np.testing.assert_allclose(model.apply(x), x - x.mean(0) * 6/7, atol=1e-12)
    with pytest.raises(ValueError):
        SharedSpectrum(np.zeros(3), np.eye(5))
