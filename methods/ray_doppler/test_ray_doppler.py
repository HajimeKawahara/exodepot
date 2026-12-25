"""Compare full ExoJAX calls, including fractional pixels and both edges."""

import jax
import numpy as np
import pytest
from exojax.postproc.response import sampling
from exojax.utils.constants import c

from methods.ray_doppler.shifts import ray_sum


@pytest.mark.parametrize("step", [0.25, 4.0])
def test_direct(step):
    rng = np.random.default_rng(928)
    f = rng.normal(size=(7, 2, 65))
    w = rng.random(7) / 7
    v = rng.uniform(-20, 20, (5, 7)) * step
    v[0] = step * np.array([0, -1, 1, -64, 64, 1.2, 3.5])
    out = ray_sum(f, w, v, step)
    with jax.enable_x64():
        nu = np.exp(-np.arange(65)[::-1] * step / c)
        for k, row in enumerate(v):
            for b in range(2):
                direct = sum(
                    h * np.asarray(sampling(nu, nu, s[::-1], c * np.expm1(u / c)))[::-1]
                    for h, s, u in zip(w, f[:, b], row)
                )
                np.testing.assert_allclose(out[k, b], direct, atol=2e-9, rtol=0)


def test_direction_and_normalization():
    f = np.zeros((2, 9))
    f[:, 4] = 1
    out = ray_sum(f, [2, 3], [[2, -2], [0, 0]], 1.0)
    expected = np.zeros_like(out)
    expected[0, 6], expected[0, 2], expected[1, 4] = 2, 3, 5
    np.testing.assert_allclose(out, expected, atol=2e-10, rtol=0)


def test_invalid():
    for v in ([0], [[3]], [[np.nan]], [[0, 0]]):
        with pytest.raises(ValueError):
            ray_sum([[0, 1]], [1], v, 1.0)
