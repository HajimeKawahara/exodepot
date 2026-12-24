import numpy as np
import pytest
from numpy.testing import assert_allclose

from contamination import envelope


def test_scan_two_models_and_three_ratios():
    h = np.array([1.0, -2.0, 0.7])
    models = np.array([[1.0, 0.2], [0.9, 0.5], [0.2, 1.0]])
    ratios = np.array([[0.3, 2.0, 4.0], [0.6, 1.4, 0.4], [0.4, 1.0, 1.0]])
    disk = [[0.0, 0.35], [0.25, 0.5], [0.01, 0.3]]
    chord = [[0.0, 0.05], [0.0, 0.3], [0.15, 0.45]]
    result = envelope(h, models, ratios, disk, chord)
    brute = []
    for i, x in enumerate(ratios.T - 1):
        f = np.linspace(*disk[i], 40001)[:, None]
        for g in chord[i]:
            values = (h * (1 + g * x) / (1 + f * x)) @ models
            brute.append(values.max(axis=0))
    peak = np.max(brute, axis=0)
    assert np.all(peak > np.max(brute[:4], axis=0))  # The third ratio matters.
    assert np.all(result.sampled <= peak + 1e-12)
    assert np.all(peak <= result.upper + 1e-12)


def test_interior_maximum():
    # 1/(1+f) - (25/27)/(1+3f) peaks at f=1/2.
    args = [1.0, -25 / 27], [[1.0], [1.0]], [[2.0], [4.0]], [[0.0, 1.0]], [[0.0, 0.0]]
    coarse = envelope(*args, intervals=9)
    fine = envelope(*args, intervals=99)
    truth = 1 / 1.5 - (25 / 27) / 2.5
    assert coarse.sampled[0] < fine.sampled[0] < truth < fine.upper[0] < coarse.upper[0]


def test_uniform_and_fixed_fractions():
    result = envelope([-1.0, 1.0], [[2.0], [1.0]], [[1.0], [1.0]], [[0.0, 1.0]], [[0.0, 1.0]])
    assert_allclose(result.sampled, [-1.0])
    assert_allclose(result.upper, [-1.0])
    fixed = envelope([1.0], [[1.0]], [[2.0]], [[0.5, 0.5]], [[0.0, 0.0]])
    assert_allclose(fixed.upper, [2 / 3])  # No implicit immaculate star.


def test_invalid_domain():
    limits = [[0.0, 1.0]]
    with pytest.raises(ValueError, match="interval per"):
        envelope([1], [[1]], [[1, 2, 3]], limits, limits)
    with pytest.raises(ValueError, match="denominator"):
        envelope([1], [[1]], [[0]], limits, limits)
    with pytest.raises(ValueError, match="nonnegative"):
        envelope([1], [[-1]], [[1]], limits, limits)
    with pytest.raises(ValueError, match="fractions"):
        envelope([1], [[1]], [[1]], [[0.3, 0.1]], limits)
