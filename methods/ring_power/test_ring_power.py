import numpy as np
import pytest

from ring_power import ring_power


def test_irregular_rings():
    rng = np.random.default_rng(19)
    ring = rng.permutation([4]*5 + [-2]*9 + [8]*12)
    basis = rng.normal(size=(26, 4))
    maps = rng.normal(size=(17, 26))
    curves = rng.normal(size=(21, 4))
    power, total = ring_power(ring, basis, maps, curves)
    for i, label in enumerate(np.unique(ring)):
        y = maps[:, ring == label].T
        expected = np.sum((y-y.mean(axis=0))**2)
        np.testing.assert_allclose(total[i], expected, atol=3e-13, rtol=0)
        for j, v in enumerate(curves):
            design = np.column_stack((np.ones(len(y)), basis[ring == label] @ v))
            coef = np.linalg.lstsq(design, y, rcond=None)[0]
            gain = expected - np.sum((y-design @ coef)**2)
            np.testing.assert_allclose(power[i, j], gain, atol=3e-13, rtol=0)


def test_signed_phase_and_constraints():
    phi = np.tile(np.arange(8) * np.pi/4, 2)
    ring = np.repeat([0, 1], 8)
    basis = np.column_stack((np.cos(phi), np.sin(phi)))
    maps = np.array([np.where(ring, 5 - 2*np.cos(phi), 3 + np.cos(phi))])
    shifts = np.linspace(-np.pi, np.pi, 121)
    curves = np.column_stack((np.cos(shifts), np.sin(shifts)))
    power, total = ring_power(ring, basis, maps, curves)
    np.testing.assert_allclose(total, [4, 16], atol=2e-14, rtol=0)
    np.testing.assert_allclose(power.sum(0)/total.sum(), np.cos(shifts)**2, atol=2e-14, rtol=0)
    with pytest.raises(ValueError, match="constant"):
        ring_power(ring, np.ones_like(basis), maps, curves)
    with pytest.raises(ValueError, match="dimensions"):
        ring_power(ring, basis, maps[:, 1:], curves)


def test_prior_trace_and_constant_maps():
    ring = np.zeros(7)
    x = np.arange(7.)
    root = np.linalg.cholesky(0.6 ** abs(x[:, None] - x))
    cov = root @ root.T
    power, total = ring_power(ring, x[:, None], root.T, [[1.]])
    direction = (x - x.mean()) / np.linalg.norm(x - x.mean())
    np.testing.assert_allclose(power.item(), direction @ cov @ direction, atol=2e-14, rtol=0)
    np.testing.assert_allclose(total.item(), np.trace(cov) - cov.sum()/7, atol=2e-14, rtol=0)
    p, t = ring_power(ring, x[:, None], np.full((3, 7), 0.1), [[1.]])
    assert not p.any() and not t.any()
    with pytest.raises(ValueError, match="constant"):
        ring_power(ring, np.full((7, 1), 0.1), root.T, [[1.]])
