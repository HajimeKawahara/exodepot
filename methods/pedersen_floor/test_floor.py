import numpy as np
import pytest

from floor import floor


def test_constrained_minima():
    # Variables are three meridional speeds and two azimuthal slips.
    rng = np.random.default_rng(19)
    for a, d, c, b in np.exp(rng.uniform(-2, 2, (100, 4))):
        pairs = np.array([[1., 0., -1.], [0., 1., -1.], [1., -1., 0.]])
        G = (pairs.T * [a, d, c]) @ pairs
        A = G[:2, :2]
        M = np.zeros((5, 5))
        M[:3, :3], M[3:, 3:] = G, A
        C = np.zeros((3, 5))
        C[:2, :2], C[:2, 3:] = np.diag([b, -b]), A
        for i, expected in zip((2, 0), floor(a, d, c, b)):
            C[2] = np.eye(5)[i]
            system = np.block([[M, C.T], [C, np.zeros((3, 3))]])
            u = np.linalg.solve(system, np.eye(8)[-1])[:5]
            np.testing.assert_allclose(u @ M @ u, expected, rtol=2e-12)


def test_independent_charges():
    a, d = 3., .04
    b = np.r_[0., np.logspace(-6, 8, 40)]
    n, i = floor(a, d, 0., -b)
    w = b*b
    np.testing.assert_allclose(n, a*w/(a*a+w) + d*w/(d*d+w))
    np.testing.assert_allclose(i, w/a + a*d*w/((a+d)*w+a*d*d))


def test_scaling_and_limits():
    scale = np.array([1e-140, 1., 1e140])
    v = floor(2*scale, scale, 3*scale, scale)
    np.testing.assert_allclose(v/scale, np.repeat(np.array(v)[:, 1:2], 3, axis=1))
    np.testing.assert_allclose(floor(2, 1, 3, 1e9), [3., 1e18/5])


def test_invalid():
    for v in ((0, 1, 0, 1), (1, -1, 0, 1), (1, 1, -1, 1), (1, 1, 0, np.nan)):
        with pytest.raises(ValueError):
            floor(*v)
