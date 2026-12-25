import numpy as np
import pytest
from scipy.linalg import null_space

from incident import launch


def test_two_channels():
    w = np.diag([1., 2.])
    f = launch(w, [[1., 1j]], [1.])
    np.testing.assert_allclose(f, [0.8, -0.2j], atol=1e-14, rtol=0.)


def test_rotated_modes():
    rng = np.random.default_rng(670)
    def draw(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    w = draw(21, 7)
    h = draw(3, 7)
    y = draw(3)
    f = launch(w, h, y)
    # Independent solution via the affine subspace of feasible fields.
    q = null_space(h)
    base = np.linalg.lstsq(h, y, rcond=None)[0]
    ref = base - q @ np.linalg.lstsq(w @ q, w @ base, rcond=None)[0]
    np.testing.assert_allclose(f, ref, rtol=0., atol=1e-12)
    np.testing.assert_allclose(h @ f, y, rtol=0., atol=1e-12)
    mix = np.linalg.qr(draw(7, 7))[0] * np.geomspace(1e-9, 1e9, 7)
    new = launch(w @ mix, h @ mix, y)
    np.testing.assert_allclose(w @ mix @ new, w @ f, rtol=0., atol=1e-12)


def test_zero_and_unique():
    np.testing.assert_array_equal(launch(np.eye(2), [[0, 1]], [0]), [0, 0])
    np.testing.assert_allclose(launch(np.eye(2), np.eye(2), [1j, 2]), [1j, 2])


def test_invalid_modes():
    for args in [
        (np.eye(3), [[1, 2]], [1]),
        (np.eye(2), [[0, 0]], [1]),
        (np.eye(2), np.ones((2, 2)), [1, 1]),
        (np.ones((3, 2)), [[1, 1]], [0]),
        (np.eye(2), [[1, 0]], [np.nan]),
        (np.eye(2), [[1, 0]], [1, 2]),
    ]:
        with pytest.raises(ValueError):
            launch(*args)
