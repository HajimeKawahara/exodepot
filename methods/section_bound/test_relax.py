import itertools

import numpy as np
import pytest

from methods.section_bound.relax import lower_bound


def test_active_outputs_and_joint_constraints():
    x = np.array(list(itertools.product((-1, 0, 1), repeat=2)))
    a, b = x.T
    # Max is at least two by the first two constraints. Equality needs
    # a + b = 0. The last constraint allows the origin.
    y = np.column_stack((2 + a+b, 2 - a-b, a*a*b*b))
    fit = lower_bound(x[::-1], y[::-1])
    np.testing.assert_allclose(fit["lower"], 2., atol=1.e-10)
    np.testing.assert_allclose(fit["weights"], [.5, .5, 0.], atol=1.e-10)
    # Inconsistent choices of the first variable on the edge and axis
    # would incorrectly give -3 for a + b + a*b.
    fit = lower_bound(x, (a + b + a*b)[:, None])
    np.testing.assert_allclose(fit["lower"], -1., atol=1.e-10)


def test_subdivision_and_interior():
    x = np.array([[0.], [1.], [-1.]])
    y = (x-.5)**2 + .3
    assert lower_bound(x, y)["lower"] < .3
    fit = lower_bound(x, y, pieces=4)
    np.testing.assert_allclose(fit["lower"], .3, atol=1.e-11)
    # The control point need not attain the minimum, even for a tight bound.
    assert (fit["point"][0] - .5)**2 + .3 >= fit["lower"] - 1.e-11


def test_triangle_relaxation_and_radius():
    x = np.array([p for p in itertools.product((-1, 0, 1), repeat=3)
                  if np.count_nonzero(p) <= 2])
    a, b, c = x.T
    # Pairwise anti-alignment can be inconsistent on a triangle.
    y = (a*b+b*c+c*a)[:, None]
    np.testing.assert_allclose(lower_bound(x, y)["lower"], -3., atol=1.e-11)
    np.testing.assert_allclose(lower_bound(x, y, [0., .5, .2])["lower"], -.1, atol=1.e-11)


def test_random_biquadratics_against_independent_dense_grid():
    rng = np.random.default_rng(187)
    x = np.array(list(itertools.product((-1, 0, 1), repeat=2)))
    for count in [1, 4]:
        c = rng.normal(size=(9, count))
        def values(p):
            a, b = p.T
            return np.stack([a**i * b**j for i, j in itertools.product(range(3), repeat=2)], axis=-1) @ c
        box = [.9, .65]
        points = np.array(list(itertools.product(np.linspace(-1, 1, 91), repeat=2))) * box
        dense = np.min(np.max(values(points), axis=1))
        prev = -np.inf
        for pieces in [1, 2, 4]:
            fit = lower_bound(x, values(x), box, pieces)
            assert prev - 1.e-10 <= fit["lower"] <= dense + 1.e-10
            assert fit["lower"] <= values(fit["point"]).max() + 1.e-10
            np.testing.assert_allclose(fit["lower"], fit["relaxation"], atol=1.e-10, rtol=0.)
            prev = fit["lower"]


def test_partial_grid_and_rejection():
    x = np.r_[np.zeros((1, 3)), np.eye(3), -np.eye(3)]
    fit = lower_bound(x, 1.+x[:, :1], radius=.5)
    np.testing.assert_allclose(fit["lower"], .5, atol=1.e-11)
    for bad in (x[:-1], x*2, np.vstack((x, x[0])), np.vstack((x, [1, 1, 0])),
                np.vstack((x, [1, 1, 1]))):
        with pytest.raises(ValueError):
            lower_bound(bad, bad)
    for bad in (-1., 1.1, np.nan):
        with pytest.raises(ValueError):
            lower_bound(x, x, radius=bad)
    with pytest.raises(ValueError):
        lower_bound(x, 1j*x)
