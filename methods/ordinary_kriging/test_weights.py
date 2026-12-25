import jax
import jax.numpy as jnp
import numpy as np
import pytest

from methods.deleted_blocks.deletion import deleted_blocks
from methods.ordinary_kriging.weights import ordinary


def direct(gram, cross):
    n = len(gram)
    k = np.ones((n + 1, n + 1))
    k[:n, :n], k[n, n] = gram, 0.
    return np.linalg.solve(k, np.r_[cross, 1.])[:-1]


def test_maps():
    t = np.array([-2., -.8, 0., .6, 2.2, 3.])
    gram = np.exp(-.5 * (t[:, None] - t)**2) + np.diag(.02 + .01 * t**2)
    l = np.linalg.cholesky(gram)
    y = np.stack([t**2, np.cos(t), np.ones(len(t))], axis=1)
    with jax.enable_x64():
        op = ordinary(l)
        cross = np.exp(-.5 * (np.array([-.2, 2., 4.])[:, None] - t)**2)
        w = jax.jit(op.weights)(cross)
        np.testing.assert_allclose(w, [direct(gram, c) for c in cross], atol=2.e-12, rtol=0.)
        np.testing.assert_allclose(w.sum(1), 1., atol=2.e-12, rtol=0.)
        loo = op.leave_one_out()
        out = loo @ y
        blocks = [[i] for i in range(len(t))]
        ref = deleted_blocks(y[:, 1], y[:, 2:], l, blocks)
        for i in range(len(t)):
            keep = np.arange(len(t)) != i
            expected = direct(gram[keep][:, keep], gram[i, keep]) @ y[keep]
            np.testing.assert_allclose(out[i], expected, atol=2.e-12, rtol=0.)
            np.testing.assert_allclose(y[i, 1] - out[i, 1], ref[i].error, atol=2.e-12, rtol=0.)
        np.testing.assert_allclose(jnp.diag(loo), 0., atol=1.e-14)
        np.testing.assert_allclose(jax.jacrev(op.weights)(cross[0]), op.precision.T, atol=1.e-13)


def test_exact_table():
    with jax.enable_x64():
        gram = .4 ** np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
        op = ordinary(np.linalg.cholesky(gram))
        np.testing.assert_allclose(op.weights(gram), np.eye(5), atol=2.e-12, rtol=0.)


@pytest.mark.parametrize("bad", [
    np.eye(1), np.ones((4, 5)), np.ones((2, 2)), np.diag([1., 0.]), np.eye(2) * 1j
])
def test_invalid(bad):
    with jax.enable_x64(), pytest.raises(ValueError):
        ordinary(bad)
