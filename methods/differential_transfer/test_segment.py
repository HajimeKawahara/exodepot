from decimal import Decimal, localcontext
import numpy as np
import pytest

from methods.differential_transfer.segment import segment


def reference(i, t, j):
    e = (-t).exp()
    b = (1 - e) / t if t else Decimal(1)
    g = (1 - b) / t if t else Decimal(1) / 2
    return e * i + b * j, b * i + g * j


@pytest.mark.parametrize("tau,dt", [
    (0., 0.), (0., 1e-21), (1e-14, -1e-16), (.125, 1e-23),
    (.05, .78), (.55, -0.52), (.5, -1e-18), (.49, .03),
    (.9, -1e-19), (1., 1e-25), (60., 1e-21), (4e6, 1e-17),
    (2e6, -2e6), (0., 2e6), (1e6, -7e5),
])
def test_contrast(tau, dt):
    args = 1.8, 2e-22, tau, dt, 0.42, 8e-23
    with localcontext() as ctx:
        ctx.prec = 128
        i, di, t, d, j, dj = map(Decimal, args)
        out, m = reference(i, t, j)
        right, n = reference(i+di, t+d, j+dj)
        expected = np.array([out, m, right-out, n-m], float)
    np.testing.assert_allclose(segment(*args), expected, rtol=3e-13, atol=0)


def test_uniform_split():
    full = segment(1.1, 1e-18, 2., 1e-19, .02, 4e-21)
    left = segment(1.1, 1e-18, 1., 5e-20, .01, 2e-21)
    right = segment(left[0], left[2], 1., 5e-20, .01, 2e-21)
    np.testing.assert_allclose([right[2], (left[3]+right[3])/2], full[2:], rtol=1e-13, atol=0)


def test_reject_gain():
    with pytest.raises(ValueError):
        segment(1., 0., 1., -2., 0., 0.)
