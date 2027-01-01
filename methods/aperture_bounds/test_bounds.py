from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from methods.aperture_bounds.bounds import absolute_bounds, block


def test_exact_reference_and_permutation():
    rng = np.random.default_rng(193)
    rows = [(rng.normal(size=(3, 91)), Fraction(4, 7)),
            (rng.normal(size=(3, 24)), Fraction(1, 9))]
    blocks = [(block(*a), w) for a, w in rows]
    bounds = absolute_bounds(blocks)
    assert bounds == absolute_bounds(reversed(blocks))
    p = c = Fraction(0)
    for data, w in rows:
        for t, y, m in data.T:
            p += w * Fraction(t) ** 2
            c += w * Fraction(t) * (Fraction(y) - Fraction(m))
    lo, hi = bounds
    assert 0 < lo**2 <= c**2 / p <= hi**2
    assert hi - lo < Fraction(1, 10**7)


def test_input_rounding_near_cancellation():
    y = np.array([1.0, 2**12 - 0.5])
    t = np.array([1.25, -1.25])
    m = y - 0.5
    lo, hi = absolute_bounds([(block(t, y, m), 1)], digits=15)
    assert lo == 0
    for signs in product([np.inf, -np.inf], repeat=6):
        p = c = Fraction(0)
        for i, (u, v, z) in enumerate(zip(t, y, m)):
            a, b, d = map(Fraction, np.nextafter([u, v, z], signs[3*i:3*i+3]))
            p += a**2
            c += a * (b - d)
        assert c**2 / p <= hi**2


def test_ties_and_distinct_grids():
    a = np.array([1.125, -2.125])
    z = np.zeros_like(a)
    x = block(a, a, z, 2)
    assert x.cross == x.power == 80
    b = block(a, a, z, 38)
    lo, hi = absolute_bounds([(x, 1), (b, 2)])
    target = Fraction(3 * 370, 64)
    assert lo**2 <= target <= hi**2


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 8192.0])
def test_range(bad):
    with pytest.raises(ValueError):
        block([bad], [1.0], [1.0])


def test_shapes_and_flags():
    with pytest.raises(ValueError):
        block([1], [1.0], [1.0])
    with pytest.raises(ValueError):
        block([1.0], [1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        block([], [], [])
    empty = block([0.0], [1.0], [1.0])
    with pytest.raises(ValueError):
        absolute_bounds([(empty, 1)])
    with pytest.raises(ValueError):
        absolute_bounds([(empty, -1)])
    with pytest.raises(ValueError):
        absolute_bounds([])
