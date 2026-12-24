import numpy as np
import pytest
from slab_modes import modes


def test_homogeneous_propagation():
    p, m, a = 2.+.1j, 3.+.2j, 6.+.4j
    h = np.array([.11, .2, .37, .5, .38])
    for grid in [h, h[:1]]:
        r = modes(grid, *[np.full_like(grid, x, dtype=complex) for x in (p, m, a)])
        for e, sign in [(p, 1), (m, -1)]:
            j = np.argmin(abs(r.index**2-e))
            np.testing.assert_allclose(r.index[j], np.sqrt(e))
            np.testing.assert_allclose(r.ex[:, j], r.ex[0, j])
            np.testing.assert_allclose(r.ex[:, j], 1j*sign*r.ey[:, j])
            np.testing.assert_allclose(r.by[:, j], r.index[j]*r.ex[:, j])
            np.testing.assert_allclose(r.ez[:, j], 0., atol=1.e-12)
            np.testing.assert_allclose(r.bz[:, j], 0., atol=1.e-12)


def test_uniform_grid_cutoff():
    n, h = 6, .25
    a = np.full(n, 3.)
    ev = modes(np.full(n, h), a, a, a).index**2
    expected = 3.-(2.*np.sin(np.arange(n)*np.pi/(2*n))/h)**2
    np.testing.assert_allclose(np.sort(ev.real), np.sort(np.repeat(expected, 2)), atol=1.e-11)
    np.testing.assert_allclose(ev.imag, 0., atol=1.e-11)


def test_power_and_flux_continuity():
    rng = np.random.default_rng(15)
    h = rng.uniform(.1, .7, 9)
    p, m, a = 2. + rng.random((3, len(h))) + .4j*rng.random((3, len(h)))
    k, x, y, e, b, d, g = modes(h, p, m, a)
    np.testing.assert_allclose(e[[0, -1]], 0.)
    np.testing.assert_allclose(g[[0, -1]], 0.)
    np.testing.assert_allclose(np.diff(b, axis=0)+.5j*(h[1:]+h[:-1])[:, None]*k*g[1:-1], 0., atol=1.e-12)
    # Integrate the axial electric loss over two half cells per interface.
    loss = (p.imag[:, None]*abs(x+1j*y)**2 + m.imag[:, None]*abs(x-1j*y)**2)/2.
    loss += a.imag[:, None]*(abs(e[:-1])**2+abs(e[1:])**2)/2.
    power = (x*d.conj()-y*b.conj()).real
    np.testing.assert_allclose(2.*k.imag*(h@power), h@loss, rtol=1.e-9, atol=1.e-13)


def test_lossless_branch_and_uniaxial_split():
    # In a uniaxial medium the TE and TM cutoffs differ.
    n, h = 5, .7
    t = np.full(n, 3.)
    k = modes(np.full(n, h), t, t, 2.*t).index
    D = (2.*np.sin(np.arange(n)*np.pi/(2*n))/h)**2
    expected = 3.-np.r_[D, D/2.]
    np.testing.assert_allclose(np.sort((k**2).real), np.sort(expected), atol=1.e-11)
    assert np.all(k.real >= -1.e-12) and np.all(k.imag >= -1.e-12)
    r = modes(np.full(n, h), t+.2, t-.2, t)
    power = (r.ex*r.by.conj()-r.ey*r.bx.conj()).real.sum(0)
    assert min(power) > -1.e-12


def test_bad_layers():
    for h, p in [([0.], [2.]), ([.1], [1.-1j]), ([.1], [np.inf]), ([.1], [2., 3.])]:
        with pytest.raises(ValueError):
            modes(h, p, [1.], [1.])
    with pytest.raises(ValueError):
        modes([1., 1.], [1., 1.], [1., 1.], [1., -1.])
