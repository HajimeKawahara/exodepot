import numpy as np
import pytest

from lemke import read_lemke


TEXT = """2
2
1 2 -2 12 3   1 .5 .25   3 2 2
1 4 -1 11 4   1 1 1      2 1 1
nl=01 nu=02
0  -1 -2 -3
-1 -4 -5 -6
0  -7 -8 -9
0 -10 -11 -12
nl=01 nu=04
0 -1 -2
1
2 3 -3 13 4  .2 .3 .1  2 1 1
nl=02 nu=03
2 -4 -5
"""


def test_axes_and_storage():
    rows = read_lemke(TEXT)
    assert list(rows) == [(1, 2), (1, 4), (2, 3)]
    line = rows[1, 2]
    np.testing.assert_array_equal(line.log_alpha, [-2, -1, 0])
    np.testing.assert_array_equal(line.log_ne, [12, 12.5])
    np.testing.assert_array_equal(line.log_temperature, [3, 3.25])
    np.testing.assert_array_equal(line.log_profile, -np.arange(1, 13).reshape(2, 2, 3))
    np.testing.assert_array_equal(line.quality, [[0, -1], [0, 0]])
    np.testing.assert_array_equal(rows[2, 3].log_profile, [[[-4, -5]]])
    assert rows[2, 3].quality[0, 0] == 2


def test_mismatched_label_or_duplicate():
    for v in (TEXT.replace("nu=04", "nu=02"),
              TEXT.replace("1 4 -1", "1 2 -1").replace("nu=04", "nu=02")):
        with pytest.raises(ValueError):
            read_lemke(v)


def test_truncated_or_extra():
    for v in ["", "1 2 3", TEXT[:-3], TEXT + "0"]:
        with pytest.raises(ValueError):
            read_lemke(v)


def test_invalid_grid_or_value():
    for v in [TEXT.replace("3 2 2", "3 0 2"), TEXT.replace(".25", "-.25"),
              TEXT.replace(" -11", " NaN"), TEXT.replace(".25", "inf")]:
        with pytest.raises(ValueError):
            read_lemke(v)
