import numpy as np
import pytest
from driven import driven


def test_independent_propagation():
    rng = np.random.default_rng(69)
    x, w = np.polynomial.legendre.leggauss(16)
    t, w = np.r_[0., .5*(x+1.), 1.], .5*w
    for _ in range(12):
        z, y = rng.uniform(.2, 1.5, (2, 7))+1j*rng.uniform(0., .5, (2, 7))
        L = rng.uniform(.01, 1.2, 7)
        s = rng.normal(size=(2, 3, 7))+1j*rng.normal(size=(2, 3, 7))
        left, right = .6+1.1j, 1.2-.4j
        V, I, mean = driven(z, y, L, s, left, right, t)
        v, i = V[0], I[0]
        close = np.testing.assert_allclose
        close(i[..., 0], -left*v[..., 0], rtol=0., atol=1.e-13)
        close(I[-1, ..., -1], right*V[-1, ..., -1], rtol=0., atol=1.e-13)
        for a in V, I:
            close(a[0, ..., 1:], a[-1, ..., :-1], rtol=0., atol=1.e-13)
        # Independently propagate both state variables from each left face.
        q = np.sqrt(z*y)
        u = t[:, None, None, None]*(q*L)
        e = 1j*s/y
        close((v-e)*np.cos(u)+1j*z*i*np.sin(u)/q+e, V, rtol=0., atol=1.e-13)
        close(i*np.cos(u)+1j*y*(v-e)*np.sin(u)/q, I, rtol=0., atol=1.e-13)
        close(np.einsum("i,i...->...", w, V[1:-1]), mean, rtol=0., atol=1.e-13)
        flux = (V*I.conj()).real
        loss = z.imag*abs(I)**2+y.imag*abs(V)**2
        absorbed = np.einsum("i,i...->...", w, loss[1:-1])
        close(flux[-1]-flux[0], L*((mean*s.conj()).real-absorbed), rtol=0., atol=2.e-13)


def test_extreme_and_reflecting():
    for value in [1., 1.+1j]:
        L = np.array([1.e-15, 1., 2000.])
        s = np.array([1.j, 1., 1.+1j])
        V, I, mean = driven([value]*3, [value]*3, L, s, 0., 1.)
        assert all(np.isfinite(a).all() for a in (V, I, mean))
        np.testing.assert_allclose(I[0, 0], 0., atol=1.e-12)
        np.testing.assert_allclose(V[-1, -1], I[-1, -1])
    for L in (1.e-15, 1.e-7, .00099, .00101):
        V, I, mean = driven([1.], [1.], [L], [1.], 1., 1.)
        np.testing.assert_allclose(V[:, 0], L/2, rtol=L)
        np.testing.assert_allclose(mean, L/2, rtol=L)


def test_invalid_data():
    for bad in [-1., np.inf, np.nan]:
        with pytest.raises(ValueError):
            driven([1.], [1.], [1.], [1.], 1., bad)
    with pytest.raises(ValueError):
        driven([1.], [1.], [1.], [1., 1.], 1., 1.)
    with pytest.raises(ValueError):
        driven([1.], [1.], [1.], [1.], 1., 1., [1.5])
