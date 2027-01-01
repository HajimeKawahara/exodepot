from fractions import Fraction
from itertools import product

import pytest

from methods.section_floor.check import power_floor


def test_incompatible_faces():
    y = {(x,): (x, x - 5) for x in (-1, 0, 1)}
    assert power_floor(y, [-3, 3]) == Fraction(5, 2)
    assert power_floor(y, [1, 0]) == 0
    assert power_floor(y, [0, 1]) == 4


def test_polynomial_and_knot_order():
    # The tight corner is (1,1). A third axis has no pair interactions.
    data = {}
    for x, y in product((1, -1, 0), repeat=2):
        v = 51 - x - 2*x*x - 3*y - 4*y*y - x*y*(5 + 6*x + 7*y + 8*x*y)
        data[x, y, 0] = (Fraction(v, 7),)
    data[0, 0, 1] = (Fraction(42, 7),)
    data[0, 0, -1] = (Fraction(60, 7),)
    assert power_floor(data, ["-1.1"]) == Fraction(6, 7)


def test_roundoff():
    y = {(x,): (0.1,) for x in (-1, 0, 1)}
    assert power_floor(y, [1]) == Fraction.from_float(0.1)
    assert power_floor(y, [1]) > Fraction("0.1")


def test_invalid():
    y = {(x,): (x,) for x in (-1, 0, 1)}
    for rows, w in [(y, [0]), (y, [2, 3]), ({(1,): (0,)}, [1]),
                    ({(1, 1, 1): (1,)}, [1]), ({(2,): (1,)}, [1])]:
        with pytest.raises(ValueError):
            power_floor(rows, w)
