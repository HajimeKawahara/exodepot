import itertools

import numpy as np
import pytest

from coverage_check import compare


def test_cell_counts():
    # Cell widths, target density and recipient probabilities per draw.
    v = np.array([0.4, 0.2, 0.3, 0.1])
    f = np.array([1., 4., 1., 5.])
    p = np.array([0.5, 0.05, 0.4, 0.05])
    n = 3
    # At a threshold of one and reference 1.5 only cells 1 and 3 qualify.
    out = compare(np.log(v), np.log(f), np.log(n*p/v), np.log(1.5), 1.)
    expected = 0.
    for row in itertools.product(range(4), repeat=n):
        weights = [v[i]*f[i]/(n*p[i]) for i in row]
        expected += np.prod(p[list(row)]) * sum(w > 1.5 for w in weights)
    np.testing.assert_allclose(out, [1.3/2., expected, np.log(.7/1.5),
                                    1.3**2/(.8**2+.5**2), 2.], rtol=1e-13)


def test_change_units_and_split_rows():
    a = compare([0., 0.], [2., 0.], [-4., 5.], 1.)
    b = compare([-np.log(2.)]*4, [-998.]*2+[-1000.]*2, [-4.]*2+[5.]*2, -999.)
    np.testing.assert_allclose(b, [*a[:3], 2*a.mass_ess, 2*a.draws_ess], rtol=1e-13)


def test_zero_density_and_empty_regions():
    z = -np.inf
    assert compare([0., 0.], [0., z], [z, z], 0.) == (1., 0., z, 1., 0.)
    assert compare([0.], [0.], [0.], 0., 1.) == (0., 0., 0., 0., 0.)
    assert compare([0.], [0.], [0.], 0.) == (1., 1., z, 1., 1.)


def test_input():
    with pytest.raises(ValueError):
        compare([0.], [-np.inf], [0.], 0.)
    with pytest.raises(ValueError):
        compare([], [], [], 0.)
    with pytest.raises(ValueError):
        compare([0.], [0.], [1., 2.], 0.)
    for bad in (np.inf, np.nan):
        with pytest.raises(ValueError):
            compare([0.], [bad], [0.], 0.)
        with pytest.raises(ValueError):
            compare([0.], [0.], [0.], bad)
    with pytest.raises(ValueError):
        compare([0.], [0.], [0.], 0., 0.)
