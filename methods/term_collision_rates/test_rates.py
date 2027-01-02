import jax
import jax.numpy as jnp
import numpy as np
import pytest

from methods.term_collision_rates.rates import split_excitation
from methods.thermal_reverse.rates import collision_matrix


def test_sums_and_level_balance():
    with jax.enable_x64():
        q = np.array([[0, 4, 10], [0, 0, 2], [0, 0, 0]])
        t = np.array([400.0, 2700.0])
        g = [1, 3, 5, 1, 3]
        e = np.array([0, 1, 400, 620, 625])
        f = jax.jit(split_excitation)(q, np.array([0, 0, 1, 2, 2]), t, e, np.array(g))
        np.testing.assert_allclose(f[:, :2, 2], 4)
        np.testing.assert_allclose(f[:, :2, 3:].sum(-1), 10)
        np.testing.assert_allclose(f[:, 2, 3], 0.5)
        np.testing.assert_allclose(f[:, 2, 4], 1.5)
        assert np.all(f[:, :2, :2] == 0) and np.all(f[:, 3:, 3:] == 0)
        flux = (g * np.exp(-e / t[:, None]))[:, :, None] * f
        np.testing.assert_allclose(flux, flux.swapaxes(-1, -2), rtol=1e-12)
        np.testing.assert_allclose(f, collision_matrix(f, t, e, g), rtol=1e-12)


def test_single_j_reverse_and_slope():
    with jax.enable_x64():
        f, df = jax.jvp(
            lambda t: split_excitation([[0, 4], [0, 0]], [0, 1], t, [0, 510], [2, 6]),
            (680.0,),
            (1.0,),
        )
        d = 4 / 3 * np.exp(510 / 680)
        np.testing.assert_allclose(f, [[0, 4], [d, 0]], rtol=1e-12)
        np.testing.assert_allclose(df[1, 0], -d * 510 / 680**2, rtol=1e-12)


def test_batched_input_and_missing_rates():
    q = np.array([[[0, 0], [0, 0]], [[0, 3], [1, 0]], [[0, 3], [0, 0]]])
    f = split_excitation(q, [0, 1], 700.0, [0, 0], [1, 2])
    assert np.all(f[0] == 0) and np.isnan(f[1]).all()
    np.testing.assert_allclose(f[2], [[0, 3], [1.5, 0]], rtol=1e-6)


def test_large_gap_with_representable_reverse():
    with jax.enable_x64():
        f = split_excitation([[0, 1e-300], [0, 0]], [0, 1], 1.0, [0, 780], [1, 1])
        np.testing.assert_allclose(f[1, 0], np.exp(780 - 300 * np.log(10)), rtol=1e-12)
        back = collision_matrix(f, 1.0, [0, 780], [1, 1])
        np.testing.assert_allclose(back[0, 1], 1e-300, rtol=1e-12)
        z = split_excitation(np.zeros((2, 2)), [0, 1], 1.0, [0, 2000], [1, 1])
        assert np.all(z == 0)


def test_one_sided_slope_at_zero_excitation():
    with jax.enable_x64():

        def downward(rate):
            q = jnp.zeros((2, 2)).at[0, 1].set(rate)
            return split_excitation(q, [0, 1], 1000.0, [0, 500], [1, 2])[1, 0]

        expected = np.exp(0.5) / 2
        np.testing.assert_allclose(jax.jacfwd(downward)(0.0), expected, rtol=1e-12)
        np.testing.assert_allclose(jax.grad(downward)(0.0), expected, rtol=1e-12)


def test_reject_invalid_tables():
    q = np.zeros((3, 3))
    for ids in ([0, 0, 2], [0, 2, 1], [-1, 1, 2], [0, 1, 3]):
        assert np.isnan(split_excitation(q, ids, 200, [0, 1, 2], [1] * 3)).all()
    for t, e, w in [(0, [0, 1], 2), (10, [1, 0], 2), (10, [0, 1], 0)]:
        assert np.isnan(split_excitation(q[:2, :2], [0, 1], t, e, [1, w])).all()
    for rate in [-1, np.inf, np.nan]:
        assert np.isnan(
            split_excitation([[0, rate], [0, 0]], [0, 1], 1, [0, 1], [1, 1])
        ).all()
    with pytest.raises(ValueError):
        split_excitation(q, [0.0, 1.0], 500, [0, 1], [1, 2])
    with pytest.raises(ValueError):
        split_excitation(q[:1], [0, 1], 500, [0, 1], [1, 2])
