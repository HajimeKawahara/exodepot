import numpy as np
import pytest
from spatial import spatial


def test_momentum_and_induction():
    # Assemble the nonlinear terms in physical horizontal coordinates.
    rng = np.random.default_rng(217)
    n, k = 4, 24
    j = np.arange(-n, n+1)
    grid = 2*np.pi*np.arange(k)/k
    basis = np.exp(1j*np.outer(grid, j))
    for _ in range(48):
        alpha, beta, w = rng.normal(size=3)
        s, ion, gas, field = rng.normal(size=4)+1j*rng.normal(size=4)
        x, nu, g, d, tau, f = rng.uniform(.1, 1., size=6)
        m = spatial(n, alpha, beta, s, w, ion, gas, field, x, nu, g, d, tau, f)
        size = m.shape[0]
        y = rng.normal(size=size)+1j*rng.normal(size=size)
        V, H = np.split(y, 2)
        dv, dh = np.split(m@y, 2)
        velocity = V+tau*f*dh
        e = np.stack([np.full(len(j), -beta), j+alpha], axis=1)
        h2 = np.sum(e**2, axis=1)
        e /= np.sqrt(h2[:, None])
        q = s-1j*w*j

        def apply(u, z, sign=1):
            p = np.sqrt(2.)*u*np.exp(1j*grid)
            a = -1j*beta*p.real[:, None]*(basis@(z[:, None]*e))
            a[:, 1] += sign*p.imag*(basis@(z*e[:, 0]))
            return np.sum((basis.conj().T@a)*e, axis=1)/k

        adv = np.column_stack([apply(gas, r) for r in np.eye(len(j))])
        un = np.linalg.solve(np.diag(q+nu+g*h2)-adv, nu*velocity)
        inertia = x*(q*velocity-apply(ion, velocity))+(1.-x)*nu*(velocity-un)
        current = -inertia/f+apply(field, H)
        electric = f*(apply(ion, H, -1)-(q+d*h2)*H)+apply(field, velocity, -1)
        np.testing.assert_allclose(dh, current, atol=2.e-11, rtol=0.)
        np.testing.assert_allclose(dv, electric, atol=2.e-11, rtol=0.)


def test_uniform_layers():
    s = -.8j
    nu = np.array([.3, 20., 1.e15])
    t = spatial(0, 0., 1., s, 0., 0., 0., 0., .15, nu, .4, .6, .2, 2.)
    c = .15*s+.85*nu*(s+.4)/(nu+.4+s)
    np.testing.assert_allclose(t[:, 1, 0], -c/(2.*(1.+.2*c)), atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(t[:, 0, 1], -2.*(s+.6), atol=1.e-14, rtol=0.)
    assert np.all(t[:, [0, 1], [0, 1]] == 0.)


def test_invalid_and_singular():
    args = [2, .1, .1, 1j, 1., 1., 1., 1., .1, 1., .1, .1, .1, 1.]
    for i, bad in [(0, -1), (1, 1j), (3, np.inf), (5, np.nan), (8, 1.1),
                   (9, 0.), (10, -.1), (11, .1j), (12, -.1), (13, 0.)]:
        a = args.copy()
        a[i] = bad
        with pytest.raises(ValueError):
            spatial(*a)
    with pytest.raises(ValueError):
        spatial(2, 0., 0., *args[3:])
    with pytest.raises(np.linalg.LinAlgError):
        spatial(0, 0., 1., -1., 1., 0., 0., 0., .5, 1., 0., 0., 0.)
