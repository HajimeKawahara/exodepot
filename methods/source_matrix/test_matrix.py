import jax
import numpy as np

from matrix import source_matrix

jax.config.update("jax_enable_x64", True)


def test_repeated_labels_and_ray_order():
    rng = np.random.default_rng(33)
    shape = (11, 19)
    t = rng.uniform(0., 2., shape)
    t[0, 0], t[1, 0], t[-1, 0] = 1.e-16, 0., 1.e4
    b, a = rng.normal(size=(2, *shape))
    surf = rng.uniform(size=shape[1])
    ids = np.array([2, 2, 0, 1, 2, 3, 3, 0, 2, 2, 1])
    fn = jax.jit(source_matrix, static_argnums=5)
    for mu in (.18, 1.):
        base, response = fn(t, b, a, surf, ids, 5, mu)
        np.testing.assert_array_equal(response[4], np.zeros(shape[1]))
        for weights in rng.normal(size=(8, 5)):
            y = surf
            for depth, off, scale, group in zip(t[::-1], b[::-1], a[::-1], ids[::-1]):
                y = y*np.exp(-depth/mu) - (off + scale*weights[group])*np.expm1(-depth/mu)
            np.testing.assert_allclose(base + weights @ response, y, rtol=1.e-12, atol=1.e-13)


def test_transparent_isothermal_and_partition():
    t = np.array([[0., 1.e-18, 2.], [0., 0., 3.]])
    base, response = source_matrix(t, 0.*t, np.ones_like(t), np.ones(3), [0, 1], 2)
    np.testing.assert_allclose(response.sum(axis=0) + base, np.ones(3), atol=1.e-14)
    np.testing.assert_allclose(response[0, 1], 1.e-18, rtol=1.e-12, atol=0.)
    np.testing.assert_array_equal(response[:, 0], np.zeros(2))


def test_bad_ray():
    t = np.ones((2, 3))
    for z, i, mu in [(-t, [0, 0], 1.), (t, [0, 1], .5), (t, [0, 0], 0.)]:
        b, a = source_matrix(z, t, t, np.ones(3), i, 1, mu)
        assert np.isnan(a).all() and np.isnan(b).all()
