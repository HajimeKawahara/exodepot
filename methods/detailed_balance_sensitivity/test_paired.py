import jax
import jax.numpy as jnp
import numpy as np
import pytest

from paired import paired_rates, response


def test_thermal_flux_and_overlapping_groups():
    n = np.array([1.0, 2.0, 4.0])
    rates = jnp.array([[0.0, 4.0, 8.0], [2.0, 0.0, 6.0], [2.0, 3.0, 0.0]])
    groups = [[(0, 1), (1, 2)], [(2, 1)]]
    x = jnp.log(jnp.array([2.0, 3.0]))
    varied = paired_rates(jnp.stack([rates, 2 * rates]), groups, x)
    flux = n[:, None] * varied
    np.testing.assert_allclose(flux, flux.swapaxes(-1, -2))
    np.testing.assert_allclose(varied[0, 1, 2], 36.0)
    np.testing.assert_allclose(varied[1, 0, 2], 16.0)


def test_driven_population_sensitivity():
    # Only the reversible collisions vary. A fixed spontaneous rate breaks LTE.
    with jax.enable_x64():
        rates = jnp.array([[0.0, 2.0], [5.0, 0.0]])

        def upper(r):
            return r[0, 1] / (r[0, 1] + r[1, 0] + 3.0)

        d = response(upper, rates, [[(0, 1)]])
        np.testing.assert_allclose(d, [0.06], rtol=1e-13)
        h = 1e-5
        fd = (upper(rates * np.exp(h)) - upper(rates * np.exp(-h))) / (2 * h)
        np.testing.assert_allclose(d, fd, rtol=1e-9)


def test_diagonal_is_not_a_pair():
    with pytest.raises(ValueError):
        paired_rates(jnp.zeros((2, 2)), [[(1, 1)]], [0.0])
