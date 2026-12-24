import numpy as np
import pytest
from intervals import interval_scores, peak_inside


def test_correlations():
    rng = np.random.default_rng(803)
    for size in (1, 9, 17, 80):
        x = rng.normal(size=(7, size))
        scores = interval_scores(x, x)
        for width in (1, size // 2 + 1, size):
            w = rng.normal(size=width)
            ref = [np.correlate(row, w, "valid") for row in x]
            np.testing.assert_allclose(scores(w), ref, rtol=0, atol=4e-14)


def test_mixtures():
    rng = np.random.default_rng(411)
    lo = rng.normal(size=(4, 27))
    hi = lo + rng.random(lo.shape)
    w = rng.normal(size=9)
    mix = rng.random((60, 4))
    grid = np.arange(lo.shape[1])
    ends = np.sort(rng.uniform(0, 18, (2, len(mix))), axis=0)
    best = peak_inside(mix @ interval_scores(lo, hi)(w), *ends)
    for i, (a, b) in enumerate(ends.T):
        x = np.r_[a, b, np.arange(np.ceil(a), np.floor(b) + 1)]
        j = x[:, None] + np.arange(len(w))
        low, high = (np.interp(j, grid, mix[i] @ y) for y in (lo, hi))
        ref = (np.where(w > 0, high, low) @ w).max()
        np.testing.assert_allclose(best[i], ref, rtol=0, atol=5e-14)
        # Test one shared realization inside the envelopes at subpixel shifts.
        f = lo + (hi - lo) * rng.random(lo.shape)
        t = np.linspace(a, b, 101)[:, None] + np.arange(len(w))
        assert (np.interp(t, grid, mix[i] @ f) @ w).max() <= best[i] + 5e-14


def test_endpoints():
    y = [[-2, -1, -4]]
    for a, b, peak in [(0, 2, -1), (.2, .5, -1.5), (1.5, 1.5, -2.5), (2, 2, -4)]:
        np.testing.assert_allclose(peak_inside(y, a, b), [peak])
    np.testing.assert_equal(peak_inside([[4]], 0, 0), [4])


def test_domain():
    for a, b in [([], []), ([[1]], [[0]]), ([[0]], [[np.inf]]), ([[0]], [[0, 0]])]:
        with pytest.raises(ValueError):
            interval_scores(a, b)
    for w in ([], [1, 2], [[1]], [np.nan]):
        with pytest.raises(ValueError):
            interval_scores([[0]], [[1]])(w)
    for a, b in [(-1, 0), (1, 0), (0, 3), (0, np.nan)]:
        with pytest.raises(ValueError):
            peak_inside([[1, 2, 3]], a, b)
