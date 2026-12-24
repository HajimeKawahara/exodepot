import numpy as np
import pytest
from sidebands import generator


def test_primitive_grid():
    # Independently evaluate the primitive velocity and induction equations
    # on a periodic grid, then project the pressure away in Fourier space.
    rng = np.random.default_rng(72)
    n = 6
    j = np.arange(-n, n+1)
    x = np.arange(40)*2*np.pi/40
    basis = np.exp(1j*np.outer(x, j))
    for _ in range(40):
        alpha, beta, delta, w, a = rng.normal(size=5)
        U, B = rng.normal(size=2)+1j*rng.normal(size=2)
        nu, eta, d = rng.uniform(size=3)
        z = rng.normal(size=(2, len(j)))+1j*rng.normal(size=(2, len(j)))
        result = generator(n, alpha, beta, delta, w, a, U, B, nu, eta, d)@z.ravel()
        k, l = j+alpha, j+delta
        e = np.stack([-beta+0*k, k], axis=1)
        e /= np.linalg.norm(e, axis=1)[:, None]
        u, b = .5*np.array([z[0]+z[1], z[0]-z[1]])

        def advect(A, v, r):
            wave = np.sqrt(2.)*A*np.exp(1j*x)
            t = -1j*beta*wave.real[:, None]*(basis@(v[:, None]*e))
            t[:, 1] += wave.imag*(basis@(r*e[:, 0]))
            return ((basis.conj().T@t)*e).sum(1)/len(x)

        h2 = k*k+beta*beta
        du = (1j*w*j-nu*h2)*u+1j*a*l*b+advect(U, u, u)-advect(B, b, b)
        db = (1j*w*j-eta*h2-d*l*l)*b+1j*a*l*u+advect(U, b, -b)-advect(B, u, -u)
        np.testing.assert_allclose(result, np.r_[du+db, du-db], atol=2.e-12, rtol=0.)


def test_unidirectional():
    for sign in (-1., 1.):
        for n in (0, 4, 12):
            m = generator(n, .3, .6, -.4, 2., 2., 7., sign*7.)
            assert max(abs(np.linalg.eigvals(m).real)) < 1.e-11
            damped = generator(n, .3, .6, -.4, 2., 2., 7., sign*7., .1, .1)
            assert max(np.linalg.eigvals(damped).real) < -.04


def test_shear_limit():
    # A steady sinusoidal flow with no magnetic perturbation.
    args = (0., .5, 0., 0., 0., 1., 0., .002, .002)
    growth = [np.linalg.eigvals(generator(n, *args)).real.max() for n in (12, 18)]
    assert growth[0] > .1
    np.testing.assert_allclose(*growth, rtol=1.e-6)
    with pytest.raises(ValueError):
        generator(1, 0., 0., *args[2:])
    with pytest.raises(ValueError):
        generator(1, *args, parallel=-.2)
