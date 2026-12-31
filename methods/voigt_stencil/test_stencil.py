import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exojax.opacity.lpf.lpf import xsmatrix
from scipy.special import voigt_profile
from stencil import add_lines


def case():
    nu = 4123. * np.exp(-np.arange(51) * 1.e-5)
    ix = np.array([-8, -1, 0, 11, 11, 22, 50, 52, 70])
    center = 4123. * np.exp(-(ix + np.linspace(-.42, .48, len(ix))) * 1.e-5)
    s = np.geomspace(.025, .071, 18).reshape(2, -1)
    return np.ones((2, len(nu))), nu, center, ix, s, .2 * s, s[:, ::-1]


@pytest.mark.parametrize("radius", [0, 5, 90])
def test_edges_and_overlaps(radius):
    with jax.enable_x64():
        a, x, c, i, s, g, w = case()
        full = voigt_profile(x - c[:, None], s[..., None], g[..., None])
        mask = np.abs(np.arange(len(x)) - i[:, None]) <= radius
        truth = a + (w[..., None] * full * mask).sum(1)
        value = jax.jit(add_lines, static_argnums=7)(a, x, c, i, s, g, w, radius)
        np.testing.assert_allclose(value, truth, rtol=3.e-6, atol=1.e-10)
        if radius == 90:
            ref = a + xsmatrix(x - c[:, None], s, g, w)
            np.testing.assert_allclose(value, ref, rtol=1.e-11)


def test_gradients_and_chunks():
    with jax.enable_x64():
        a, x, c, i, s, g, w = case()
        def evaluate(offset):
            return add_lines(a, x, c + offset, i, s, g, w, 4).sum()
        step = 1.e-6
        grad = (evaluate(step) - evaluate(-step)) / (2. * step)
        np.testing.assert_allclose(jax.grad(evaluate)(0.), grad, atol=1.e-6, rtol=2.e-4)
        b = add_lines(a, x, c, i, s, g, w, 4)
        value = a
        for k in [slice(4), slice(4, None), slice(0)]:
            value = add_lines(value, x, c[k], i[k], s[:, k], g[:, k], w[:, k], 4)
        np.testing.assert_allclose(value, b, atol=1.e-13)


def test_reject_invalid_layout():
    a, x, c, i, s, g, w = case()
    for ix, width, radius in [(i * 1., s, 2), (i, s.T, 1), (i, s, -1)]:
        with pytest.raises(ValueError):
            add_lines(a, x, c, ix, width, g, w, radius)
