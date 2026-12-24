import numpy as np
import pytest

from periodic import response


def test_thermal_lag_in_time():
    # Periodic particular solution at four angular frequencies.
    w = np.array([0., 1., 3., 8.])
    f = np.array([2., 0., 1j, 1.])[:, None, None]
    x, err = response([[-2.]], [[5.]], w, f)
    assert np.max(err) < 1e-14
    phase = np.exp(-1j * np.outer(np.arange(77) / 9, w))
    left = (phase * (-5j * w)) @ x[:, 0, 0]
    right = phase @ (f[:, 0, 0] - 2 * x[:, 0, 0])
    np.testing.assert_allclose(left.real, right.real, atol=2e-14)
    np.testing.assert_allclose(x[0], 1.)
    assert err[1, 0] == 0


def test_coupled_algebraic_balance():
    c = np.diag([2., 1., 0.])
    j = np.array([[-4., 1., 2.], [2., -3., 0.], [1., 1., -1.]])
    # The eliminated static second row cancels the first.
    with pytest.raises(np.linalg.LinAlgError):
        response(j, c, [0.], np.eye(3)[None])
    j[0, 0] -= 1.
    w = np.array([0., 2., -2., 9., 50.])
    f = np.broadcast_to(np.eye(3), (len(w), 3, 3))
    x, err = response(j, c, w, f)
    assert np.max(err) < 1e-13
    np.testing.assert_allclose(x[1], x[2].conj(), atol=1e-14)
    for k, rate in enumerate(w):
        expected = np.linalg.solve(-1j * rate * c - j, f[k])
        np.testing.assert_allclose(x[k], expected, atol=1e-13)


def test_complex_cases_and_scaling():
    rng = np.random.default_rng(701)
    j, c = (rng.normal(size=(7, 7)) + 1j*rng.normal(size=(7, 7)) for _ in range(2))
    w = np.array([1e-6, .1, 5.5, 1e6])
    f = rng.normal(size=(4, 7, 3)) * np.array([1e-200, 1., 1e200])
    x, err = response(j, c, w, f)
    assert np.max(err) < 1e-13
    for i, rate in enumerate(w):
        np.testing.assert_allclose(x[i], np.linalg.solve(-1j * rate * c - j, f[i]),
                                   atol=0., rtol=1e-11)


def test_invalid_inputs_and_singular_shift():
    f = np.ones((1, 1, 1))
    with pytest.raises(np.linalg.LinAlgError):
        response([[-2j]], [[1.]], [2.], f)
    with pytest.raises(ValueError):
        response([[0.]], [[1.]], [1j], f)
    with pytest.raises(ValueError):
        response([[0.]], [[np.nan]], [1.], f)
    with pytest.raises(ValueError):
        response([[0.]], [[1.]], [1., 2.], f)
