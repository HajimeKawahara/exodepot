import numpy as np
import pytest
from line import response


def test_direct_solution():
    rng = np.random.default_rng(24)
    grid, weight = np.polynomial.legendre.leggauss(32)
    for _ in range(20):
        z, y = rng.uniform(.2, 2., (2, 6)) + 1j*rng.uniform(0., .5, (2, 6))
        length = rng.uniform(.01, 1., 6)
        end = .8-1.1j
        r = response(z, y, length, end)
        v, i = 1., end
        means = []
        for Z, Y, L in zip(z[::-1], y[::-1], length[::-1]):
            q = np.sqrt(Z*Y)
            x = np.r_[L, (grid+1)*L/2]
            co, si = np.cos(q*x), -1j*np.sin(q*x)/q
            V, I = co*v + si*Z*i, co*i + si*Y*v
            means.append([weight @ abs(u[1:])**2 / 2 for u in (V, I)])
            v, i = V[0], I[0]
        np.testing.assert_allclose(r.admittance, i/v, rtol=1.e-12)
        np.testing.assert_allclose([r.voltage2, r.current2],
                                   np.array(means[::-1]).T/abs(v)**2, rtol=1.e-12)
        np.testing.assert_allclose(r.transmitted+sum(r.shunt+r.series), (i/v).real,
                                   rtol=1.e-12)


def test_limits():
    z = np.array([1., 1.+.4j, 1.+10j])
    r = response(z, z, [0., .7, 1000.])
    np.testing.assert_allclose(r.admittance, 1.)
    np.testing.assert_allclose(r.shunt, r.series)
    np.testing.assert_allclose(sum(r.shunt+r.series), 1.)
    assert r.transmitted == 0.
    # Open load and short interval. The mean current squared approaches |y L|^2/3.
    r = response([1.+1j], [2.+3j], [1.e-16], end=0.)
    np.testing.assert_allclose(r.current2, 13.e-32/3, rtol=1.e-11, atol=0.)
    r = response(1, [1+1j, 1+1j], [[.5, .5], [.1, .9]], end=[.2, .2])
    np.testing.assert_allclose(r.admittance[0], r.admittance[1])
    np.testing.assert_allclose(r.shunt.sum(-1)+r.transmitted, r.admittance.real)


def test_invalid():
    for args in [([], [], []), ([1], 2, -1), ([-1], 1, 1), (1, [1-1j], 1),
                 ([2], 1, 1, -1), (1, [1], 2j), ([1], 2, np.nan)]:
        with pytest.raises(ValueError):
            response(*args)
