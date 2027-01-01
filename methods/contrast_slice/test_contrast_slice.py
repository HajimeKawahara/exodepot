import numpy as np
import pytest
from numpy.testing import assert_allclose

from contrast_slice import contrast_slice


@pytest.mark.parametrize("n", [None, 3, 1])
def test_conditional_gaussian(n):
    rng = np.random.default_rng(281)
    root = rng.normal(size=(9, 6))
    root -= root.mean(axis=0)
    c = np.array([1., -2., 1., 0., 0., 0., 0., 0., 0.])
    span = None if n is None else np.linalg.qr(rng.normal(size=(6, n)))[0]
    basis = root if span is None else root @ span
    cov = basis @ basis.T
    cross = cov @ c
    var = c @ cross
    for target in (0., -0.4):
        z, u = contrast_slice(root, c, span, value=target)
        assert u.shape == (6, basis.shape[1] - 1)
        assert_allclose(root @ z, cross * target / var, atol=2e-13, rtol=0)
        remaining = root @ u
        assert_allclose(remaining @ remaining.T, cov - np.outer(cross, cross) / var,
                        atol=2e-13, rtol=0)
        x = rng.normal(size=u.shape[1])
        state = z + u @ x
        assert_allclose(c @ root @ state, target, atol=2e-13, rtol=0)
        assert_allclose(state @ state, target**2 / var + x @ x, atol=2e-13, rtol=0)


def test_unsupported_contrast_and_input_checks():
    root = np.eye(3)
    with pytest.raises(ValueError, match="unresolved"):
        contrast_slice(root, [0, 0, 1], root[:, :2])
    with pytest.raises(ValueError, match="unresolved"):
        contrast_slice(root - 1/3, [1, 1, 1], value=1.)
    with pytest.raises(ValueError, match="orthonormal"):
        contrast_slice(root, [1, 0, 0], 2 * root)
    with pytest.raises(ValueError, match="finite"):
        contrast_slice(root, [1, 0, np.nan])
