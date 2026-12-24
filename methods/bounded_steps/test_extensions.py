import itertools

import jax
import numpy as np
import pytest

from extensions import rank_steps


jax.config.update("jax_enable_x64", True)


def test_saturated():
    # One response lies in the fitted span but the fitted step cannot move.
    out = rank_steps([2., 1.], [[1.], [0.]], np.eye(2), -1., 0.)
    np.testing.assert_allclose(out["gain"], [3., 1.])
    np.testing.assert_allclose(out["projected"], [0., 1.])
    np.testing.assert_allclose(out["steps"][:, -1], 1.)


def test_refitted_null():
    out = rank_steps([2., 3.], [[1.], [0.]], [[0., 0.], [0., 2.]], -5., 5., [1., .5])
    np.testing.assert_allclose(out["null"], [2.])
    np.testing.assert_allclose(out["gain"], [0., 5.])
    np.testing.assert_allclose(out["projected"], out["gain"])


def test_exhaustive():
    rng = np.random.default_rng(127)
    r = rng.normal(size=10)
    J = rng.normal(size=(10, 2))
    G = rng.normal(size=(10, 7))
    out = rank_steps(r, J, G, -.2, [.1, 0.], .3)

    def cost(A):
        best = np.inf
        for face in itertools.product(*[[-.2, .1, None], [-.2, 0., None], [0., .3, None]][:A.shape[1]]):
            x = np.array(face, float)
            free = np.isnan(x)
            y = r - A[:, ~free] @ x[~free]
            x[free] = np.linalg.lstsq(A[:, free], y, rcond=None)[0]
            if np.all(x >= [-.2, -.2, 0.][:x.size]) and np.all(x <= [.1, 0., .3][:x.size]):
                best = min(best, np.linalg.norm(r - A @ x)**2)
        return best

    ref = cost(J) - np.array([cost(np.column_stack((J, g))) for g in G.T])
    assert np.all(np.abs(ref - out["gain"]) <= out["error"] + 1.e-12)


def test_invalid():
    for x in (np.nan, 2., 1j):
        with pytest.raises(ValueError):
            rank_steps([1.], [[1.]], [[1.]], x, 3.)
    with pytest.raises(ValueError):
        rank_steps([1., 2.], [[1.]], [[1.]], -1., 1.)
