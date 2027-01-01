"""Synthetic mixed lines with an analytic uniform slab average."""

import numpy as np
import pytest

from methods.profile_exchange.exchange import exchange


def slab(t, j):
    f = -np.expm1(-t) / t
    response = (1 - f) / t
    return 2 * f + response * j, response


def setup():
    w = np.array([1., 2., 0.5])
    p = np.array([[0.1, .35, .4], [.4, .1, .8]])[:, :, None]
    p = p * np.ones((1, 1, 2))
    t = np.array([[1., 3.], [2., 1.]])
    j = t * np.array([[.5], [1.5]])
    tc = np.full((3, 2), .7)
    return w, p, t, j, tc, .1 * tc


def test_shared_and_balance():
    w, p, t, j, tc, jc = setup()
    a = exchange(w, p, t, j, tc, jc, slab)
    k = tc + (p * t[:, None]).sum(0)
    e = jc + (p * j[:, None]).sum(0)
    direct = slab(k, e)[0]
    expected = (k * direct - e) - (tc * slab(tc, jc)[0] - jc)
    np.testing.assert_allclose(a.line.sum(0) + w @ (tc * a.background), w @ expected)
    np.testing.assert_allclose(t * a.external - a.loss * j, a.line)
    for i in range(len(t)):
        delta = np.zeros_like(j)
        delta[i] = 1e-4
        other = exchange(w, p, t, j + delta, tc, jc, slab)
        np.testing.assert_allclose((other.mean[i] - a.mean[i]) / 1e-4, a.response[i])
        np.testing.assert_allclose(other.external[i], a.external[i])


def test_coincident():
    w, p, t, j, tc, jc = setup()
    p[1] = p[0]
    pair = exchange(w, p, t, j, tc, jc, slab)
    joint = exchange(w, p[:1], t.sum(0, keepdims=True), j.sum(0, keepdims=True), tc, jc, slab)
    np.testing.assert_allclose(pair.line.sum(0), joint.line[0])
    np.testing.assert_allclose(pair.mean[1], joint.mean[0])


def test_zero():
    w, p, t, j, tc, jc = setup()
    a = exchange(w, p, 0 * t, 0 * j, tc, jc, slab)
    np.testing.assert_array_equal(a.background, 0.)
    np.testing.assert_array_equal(a.line, 0.)


@pytest.mark.parametrize("index", [0, 1, 2, 5])
def test_invalid(index):
    args = list(setup())
    args[index] = args[index][:-1]
    with pytest.raises(ValueError):
        exchange(*args, slab)


def test_underresolved():
    w, p, t, j, tc, jc = setup()
    with pytest.raises(ValueError):
        exchange(w, p * .9, t, j, tc, jc, slab)


def test_invalid_solver():
    with pytest.raises(ValueError):
        exchange(*setup(), lambda k, e: (e, np.nan * e))
