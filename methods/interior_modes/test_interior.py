import numpy as np
import pytest

from interior import interior


def test_direct_product():
    rng = np.random.default_rng(7)
    for m in (1, 3):
        def draw(shape):
            return rng.normal(size=shape) + 1j*rng.normal(size=shape)
        t = np.eye(2*m) + 0.08*draw((5, 2*m, 2*m))
        p = np.exp(-rng.random((6, m))*.35 + 1j*rng.normal(size=(6, m)))
        y = draw((2*m, 4))
        f, b = interior(t, p, y)

        product = np.eye(2*m)
        for i, v in enumerate(p):
            product = np.diag(np.r_[v, 1/v]) @ product
            if i < len(t):
                product = t[i] @ product
        left = np.linalg.solve(product[m:, m:], y[m:] - product[m:, :m] @ y[:m])
        field = np.vstack((y[:m], left))
        for i, v in enumerate(p):
            np.testing.assert_allclose(f[i], field[:m], atol=1e-12, rtol=1e-12)
            field = np.diag(np.r_[v, 1/v]) @ field
            np.testing.assert_allclose(b[i], field[m:], atol=1e-12, rtol=1e-12)
            if i < len(t):
                field = t[i] @ field


def test_opaque_middle():
    t = np.array([[[1., .1], [.2, 1.]], [[1., -.3], [-.4, 1.]]])
    f, b = interior(t, [[.5], [0.], [.25]], [[2.], [4.]])
    np.testing.assert_allclose(f.ravel(), [2., .98, -.3])
    np.testing.assert_allclose(b.ravel(), [-.2, 1., 4.])


def test_one_layer():
    f, b = interior(np.empty((0, 2, 2)), [[1j]], [[1.], [2.]])
    np.testing.assert_array_equal(f, [[[1.]]])
    np.testing.assert_array_equal(b, [[[2.]]])


def test_invalid_inputs():
    t = np.eye(2)[None]
    for p in ([[1.], [1.2]], [[np.nan], [1.]], [[1.]], []):
        with pytest.raises(ValueError):
            interior(t, p, [[1.], [2.]])
    with pytest.raises(np.linalg.LinAlgError):
        interior(np.zeros_like(t), [[1.], [1.]], [[1.], [2.]])
