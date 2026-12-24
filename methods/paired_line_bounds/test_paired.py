import numpy as np
import pytest

from paired import log_loss_weights, paired_support


def test_interior_and_endpoints():
    # For q = 1/2 set x = exp(-t/2). The objective is x - x**2.
    np.testing.assert_allclose(paired_support(1, -1, 8, 0.5, 0.8), 0.25, rtol=0, atol=1e-15)
    x = np.exp(-0.05)
    np.testing.assert_allclose(paired_support(1, -1, 0.1, 0.5), x - x**2)
    np.testing.assert_allclose(paired_support(2, -1, 3, 1), -np.expm1(-3.0))
    np.testing.assert_allclose(paired_support(1, -2, 3, 0), -np.expm1(-3.0))
    assert paired_support(-2, -1, 10, 0.3) == 0
    assert paired_support(1, 3, 0, 0.4) == 0
    assert paired_support(0, 1, 1e-19, 0.2) == pytest.approx(2e-20, abs=1e-34)


def test_dense_depth_search():
    a, b = np.random.default_rng(7).normal(size=(2, 64))
    t = np.linspace(0, 12, 20001)
    opt = paired_support(a, b, 12, 0.13, 0.18)
    grid = np.maximum.reduce([
        (-a[:, None] * np.expm1(-t) - b[:, None] * np.expm1(-q * t)).max(axis=1)
        for q in (0.13, 0.15, 0.18)
    ])
    # At an interior maximum |f''| <= |a| + |b|.
    err = (np.abs(a) + np.abs(b)) * t[1]**2 / 8
    assert np.all(opt >= grid - 2e-14)
    assert np.all(opt <= grid + err + 2e-14)


def test_mixed_detector_and_partial_cover():
    rng = np.random.default_rng(152)
    # Distinct nonnegative response maps and signed detector weights.
    k = rng.uniform(size=(2, 6, 17)) / 52
    k[:, 0] = 0
    w = rng.normal(size=(2, 6))
    v = log_loss_weights(w, k.sum(axis=2))
    a, b = np.einsum("li,lij->lj", v, k)
    bound = paired_support(a, b, 4, 0.1, 0.25).sum()
    t = rng.uniform(0, 4, (1000, 17))
    q = rng.uniform(0.1, 0.25, t.shape)
    cover = rng.uniform(size=t.shape)
    loss = -np.expm1(-np.stack((t, q * t))) * cover
    d = np.einsum("lij,lnj->lni", k, loss)
    scores = np.einsum("li,lni->n", w, -np.log1p(-d))
    assert scores.max() <= bound
    assert log_loss_weights(-2, 0.4) == -2
    assert log_loss_weights(3, 0) == 3
    np.testing.assert_allclose(log_loss_weights(1, 0.4), -np.log(0.6) / 0.4)


def test_invalid_bounds():
    for t, lo, hi in [(-1, 0, 1), (1, 0.4, 0.3), (2, 0, 1.1), (1, 0, np.nan)]:
        with pytest.raises(ValueError):
            paired_support(1, 1, t, lo, hi)
    with pytest.raises(ValueError):
        log_loss_weights(1, 1)
