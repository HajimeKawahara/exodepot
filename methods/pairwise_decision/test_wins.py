"""Exact scalar Gaussian checks on dependent comparisons."""
import numpy as np
import pytest
from scipy.stats import norm

from methods.pairwise_decision.wins import calibrate


def test_one_pair():
    gap = norm.isf(.01) + norm.ppf(.8)
    r = calibrate(2, gap, 0., 1.)
    np.testing.assert_allclose(r.power, .8, atol=1.e-14)
    np.testing.assert_allclose(r.error, .01, atol=1.e-14)
    assert r.decide([gap]) == 0 and r.decide([0.]) == 1
    assert r.decide([gap/2]) == r.decide(r.first) == r.decide(r.second) == -1


def test_wide_gap_and_cycle():
    r = calibrate(3, 10., -4., 1.)
    np.testing.assert_array_equal(r.first, [3.]*3)
    np.testing.assert_array_equal(r.second, r.first)
    np.testing.assert_allclose(r.error, 2.*norm.sf(7.))
    assert r.decide([4.,2.,4.]) == -1
    assert r.decide([2.,2.,2.]) == 2


def test_perfect_dependence():
    # Integrate all decisions analytically under a single shared Gaussian.
    rng = np.random.default_rng(88474)
    for n in (2,3,4,5):
        i,j = np.triu_indices(n,1)
        for _ in range(10):
            s = rng.uniform(.4, 1., len(i))
            b = rng.normal(size=len(i))
            a = b + s*rng.uniform(1., 7., len(i))
            r = calibrate(n, a, b, s)
            for k in range(n):
                mu = np.where(i == k, a, np.where(j == k, b, rng.normal(size=len(i))))
                slope = s*rng.choice([-1.,1.], len(i))
                cuts = np.unique((np.array(r[:2])-mu)/slope)
                points = np.r_[cuts[0]-1., .5*(cuts[:-1]+cuts[1:]), cuts[-1]+1.]
                masses = np.diff(norm.cdf(np.r_[-np.inf,cuts,np.inf]))
                result = np.array([r.decide(mu+slope*x) for x in points])
                assert masses[result == k].sum() >= r.power[k] - 1.e-13
                assert masses[(result >= 0) & (result != k)].sum() <= r.error[k] + 1.e-13
                assert r.error[k] <= .01 + 1.e-13


@pytest.mark.parametrize("bad", [(1,1,0,1), (3,[1,2],0,1), (2,0,1,1), (2,1,0,0),
                                 (3,1,np.nan,1), (2,1,0,np.inf)])
def test_invalid(bad):
    with pytest.raises(ValueError):
        calibrate(*bad)


def test_scores():
    r = calibrate(3, [4.,5.,6.], 0., 1.)
    for x in ([1.,2.], [1.,2.,np.nan]):
        with pytest.raises(ValueError):
            r.decide(x)
