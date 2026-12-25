import jax
import numpy as np
import pytest

from methods.anchored_grid.interpolate import anchored_weights


def test_nested_sections_and_gradients():
    # Coarse pair grid with one nonuniform full axis and an off-center anchor.
    knots = [[-2., -1., 0., 0.5, 3.], [0., 1., 2., 3.], [-1., 0., 1.]]
    pairs = {(0, 1): [[0, 2, 4], [0, 1, 2, 3]]}
    with jax.enable_x64():
        indices, weights = anchored_weights(knots, [2, 1, 1], pairs)
        x, y, z = (np.array(g)[i] for i, g in zip(indices.T, knots))
        assert len(x) == 1 + 4 + 3 + 2 + 2 * 3
        values = np.stack([x**3 + z**2, x**2 * y**3 - z], axis=1)
        p = np.array([0.34, 1.2, -0.58])

        def model(u):
            return weights(u) @ values

        a, b, c = p
        np.testing.assert_allclose(jax.jit(model)(p), [a**3 + c**2, a**2 * b**3 - c], atol=1e-12)
        expected = [[3 * a**2, 0., 2 * c], [2 * a * b**3, 3 * a**2 * b**2, -1.]]
        np.testing.assert_allclose(jax.jacrev(model)(p), expected, atol=1e-12)
        w = jax.vmap(weights)(np.stack([x, y, z], axis=1))
        np.testing.assert_allclose(w, np.eye(len(x)), atol=1e-12)
        assert np.isnan(weights([0., -0.01, 0.])).all()


def test_omitted_interaction():
    # A pure triple product vanishes on every coordinate plane at zero.
    row = [0, 1, 2]
    cuts = {k: [row, row] for k in [(0, 1), (0, 2), (1, 2)]}
    with jax.enable_x64():
        for expected in [0., -0.12]:
            i, w = anchored_weights([[-1., 0., 1.]] * 3, [1] * 3, cuts)
            got = w([0.5, -0.4, 0.6]) @ (i - 1).prod(1)
            np.testing.assert_allclose(got, expected, atol=1e-12)
            cuts[(0, 1, 2)] = [row] * 3


def test_invalid_grid():
    row = [0, 1, 2]
    for cuts in [{(0, 1): [[0, 2], row]}, {(1, 0): [row, row]}, {(0, 1, 2): [row] * 3}]:
        with pytest.raises(ValueError):
            anchored_weights([row] * 3, [1] * 3, cuts)
