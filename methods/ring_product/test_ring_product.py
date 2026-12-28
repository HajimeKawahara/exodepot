import numpy as np
import pytest

from ring_product import RingProduct


def example():
    labels = np.repeat([2, 1, 3], [5, 7, 9])
    phi = np.arange(21)*1.23
    waves = np.column_stack([np.cos(phi), np.sin(phi), np.sin(2*phi)])
    curve = np.array([-.7, .2, 1.])
    q = np.array([1., -3., 2.])[labels-1] + (labels-1.7)*(waves @ curve)
    return RingProduct(labels, waves), q, curve


def test_reconstruction():
    product, q, curve = example()
    x = product.start(q, curve)
    np.testing.assert_allclose(x, product.start(q+5., -3.*curve), atol=2e-14)
    field, jac = product.evaluate(x)
    np.testing.assert_allclose(field, q-q.mean(), atol=2e-14)
    np.testing.assert_allclose(jac.mean(0), 0., atol=2e-14)


def test_derivatives():
    product, q, curve = example()
    x = product.start(q, curve)
    _, jac = product.evaluate(x)
    for column, dx in zip(jac.T, np.eye(len(x)), strict=True):
        diff = product.evaluate(x+dx)[0] - product.evaluate(x-dx)[0]
        np.testing.assert_allclose(column, diff/2, atol=2e-14, rtol=0.)


def test_undefined_scale_or_amplitude():
    product, q, _ = example()
    with pytest.raises(ValueError, match="nonzero"):
        product.start(q, [0., 1., 1.])
    with pytest.raises(ValueError, match="constant"):
        RingProduct([1, 1], [[2], [2]]).start([1, 2], [1])
