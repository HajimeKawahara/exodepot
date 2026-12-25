import numpy as np
import pytest

from methods.support_separation.gap import search
from methods.stellar_mixture.mixture import support


def points(z, slack=0.):
    def call(w):
        x = z[:, np.argmax(w @ z)]
        return x, w @ x + slack
    return call


def test_rectangle():
    a = np.array([[4., 3., 3.], [9., 0., 6.]])
    b = np.array([[0., 1., 0.], [0., 2., 5.]])
    r = search(a[:, :1], b[:, :1], points(a), points(b))
    np.testing.assert_allclose([r.lower, r.upper], 2., atol=1.e-6)
    np.testing.assert_allclose(r.weights, [1., 0.], atol=1.e-6)
    assert r.steps >= 2


def test_continuous():
    rng = np.random.default_rng(1901)
    for _ in range(12):
        vec, radii = rng.normal(size=8), rng.uniform(.01, .4, 2)
        a, b = np.zeros_like(vec), vec
        def ball(x, r):
            return lambda w: (x + r*w/np.linalg.norm(w), w@x + r*np.linalg.norm(w))
        seeds = [x[:, None] + .9*r*np.eye(len(x), 1) for x, r in zip((a,b), radii)]
        ans = search(*seeds, ball(a, radii[0]), ball(b, radii[1]))
        exact = np.linalg.norm(vec) - radii.sum()
        assert ans.lower - 1.e-10 <= exact <= ans.upper + 1.e-10
        assert ans.upper - ans.lower < 1.e-5
        assert abs(np.linalg.norm(ans.weights)-1.) < 1.e-12


def test_many_stars():
    # A grey disk rescales both channels by an unknown common factor.
    disk = np.array([[1., .8], [1., .8]])
    chord = np.ones((2, 1))
    def star(y):
        def call(w):
            bound = support(w*y, disk, chord)
            return y/(disk @ bound.disk), bound.upper
        return call
    a, b = np.array([2., 2.]), np.ones(2)
    ans = search(a[:, None], b[:, None], star(a), star(b))
    np.testing.assert_allclose([ans.lower, ans.upper], np.sqrt(2.)*.75, atol=1.e-10)


def test_overlap():
    a, b = np.array([[4., 0.]]), np.array([[2.]])
    ans = search(a[:, :1], b, points(a), points(b))
    assert ans.upper < 1.e-6 and ans.lower == 0. and ans.weights is None


def test_loose_bound():
    a, b = np.array([[4.]]), np.array([[2.]])
    ans = search(a, b, points(a, .5), points(b, .8))
    np.testing.assert_allclose([ans.lower, ans.upper], [.7, 2.])


def test_short_search():
    a, b = np.array([[4., 2.]]), np.array([[0., 1.]])
    ans = search(a[:, :1], b[:, :1], points(a), points(b), steps=1)
    np.testing.assert_allclose([ans.lower, ans.upper], [1., 4.])


def test_contract():
    a, b = np.ones((2,1)), np.zeros((2,1))
    with pytest.raises(ValueError, match="witness exceeds"):
        search(a, b, points(a, -.1), points(b))
    with pytest.raises(ValueError, match="finite witness"):
        search(a, b, points(a), lambda w: (w, np.nan))
    with pytest.raises(ValueError, match="known column"):
        search(a, b, points(2*a), points(b))
    with pytest.raises(ValueError, match="matrices"):
        search(a, b.T, points(a), points(b))
