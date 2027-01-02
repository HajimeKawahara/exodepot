import numpy as np
import pytest

from methods.transit_channels.channels import log_channels, split_sky


def test_channel_axis_even_for_square_grid():
    # Both middle dimensions are five. Additivity cannot identify the right axis.
    x = np.arange(2 * 5 * 5 * 3, dtype=float).reshape(2, 5, 5, 3)
    star, source = split_sky(x, 3, 5)
    np.testing.assert_array_equal(star + source, x)
    np.testing.assert_array_equal(source[:, -1], x[:, -1])
    assert not source[:, :-1].any() and not star[:, -1].any()
    assert np.all(star[:, 0, -1] > 0)
    assert not np.shares_memory(source, x) and not np.shares_memory(star, x)


def test_detector():
    rng = np.random.default_rng(15)
    cube = rng.uniform(-0.01, 0.02, (2, 6, 9, 3))
    w = rng.dirichlet(np.ones(4))
    star, source = split_sky(cube, 4, 9)

    def observe(x):
        return -np.log1p(x[:, -1] - np.einsum("k,pkvm->pvm", w, x[:, :4]))

    t, a, e = log_channels(np.einsum("k,pkvm->pvm", w, cube[:, :4]), cube[:, -1])
    np.testing.assert_allclose(t, observe(cube))
    np.testing.assert_allclose(a, (t + observe(star) - observe(source)) / 2)
    np.testing.assert_allclose(e, (t + observe(source) - observe(star)) / 2)
    np.testing.assert_allclose(a + e, t, atol=1e-17)


def test_null_and_canceling_signals():
    x = np.array([-0.03, 0.0, 0.15])
    t, a, e = log_channels(x, x)
    np.testing.assert_array_equal(t, 0)
    np.testing.assert_allclose(a, np.arctanh(x))
    np.testing.assert_allclose(e, -a)
    np.testing.assert_array_equal(log_channels(x, 0)[2], 0)
    np.testing.assert_array_equal(log_channels(0, x)[1], 0)


def test_tiny_secondary_term_and_broadcast():
    tiny = 1e-24
    a = np.array([[0.0], [0.5]])
    t, star, e = log_channels(a, [tiny, 0])
    assert t.shape == (2, 2)
    np.testing.assert_allclose(e[:, 0], -tiny * np.array([1, 1.5]), rtol=1e-14)
    np.testing.assert_allclose(star + e, t, atol=1e-30)


def test_invalid_layout_and_nonpositive_flux():
    for x in (np.zeros((1, 3, 1)), np.zeros((1, 7, 5, 1)), np.full((1, 5, 7, 1), np.nan)):
        with pytest.raises(ValueError):
            split_sky(x, 3, 7)
    for args in ((1, 1), (-0.1, -1), (0.8, -0.3), (np.inf, 0), (0, np.nan), (1j, 0)):
        with pytest.raises(ValueError):
            log_channels(*args)
