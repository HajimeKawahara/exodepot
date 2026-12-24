import numpy as np
import pytest

from hull import peak_bounds


def test_two_domains_and_tied_peaks():
    grid = np.linspace(-2., 2., 9)
    mask = np.ones((8, 8, 2), bool)
    mask[:, 4:, 1] = False
    calls = []

    def sample(points, level):
        calls.append(len(points))
        x, y = points.T
        z = np.column_stack((3.-(abs(x)-.83)**2-2.*(y-.21)**2, -(x-.13)**2-(y-.6)**2))
        err = .05/4**level
        return z-err, z+err

    limits = peak_bounds(sample, grid, grid, [[2., 4.], [2., 2.]], 7, cells=mask)
    truth = np.array([3., -.36])
    assert np.all(limits[:, 0] <= truth) and np.all(truth <= limits[:, 1])
    assert np.max(np.diff(limits, axis=1)) < .00015
    assert calls[0] == 81 and sum(calls) < 2000


def test_exact_bilinear_and_interior_quadratic():
    def bilinear(z, level):
        x, y = z.T
        v = (x*y+x-y)[:, None]
        return v, v

    def curve(z, level):
        v = (-np.sum(z*z, axis=1))[:, None]
        return v, v

    grid = [-1., 1.]
    np.testing.assert_array_equal(peak_bounds(bilinear, grid, grid, [[0., 0.]], 3), [[1., 1.]])
    np.testing.assert_array_equal(peak_bounds(curve, grid, grid, [[2., 2.]], 1), [[-2., 0.]])


def test_bad_grid_bracket_and_domain():
    def sample(points, level):
        return np.ones((len(points), 1)), np.zeros((len(points), 1))

    for x, c, mask in [([0., 0.], 1., None), ([0., 1.], -1., None),
                       ([0., 1.], 1., np.zeros((1, 1, 1), bool)), ([0., 1.], 1., None)]:
        with pytest.raises(ValueError):
            peak_bounds(sample, x, [0., 1.], [[c, c]], 2, cells=mask)
