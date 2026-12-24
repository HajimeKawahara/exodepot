import numpy as np
import pytest
from cascade import cascade


def test_short_random_stacks():
    rng = np.random.default_rng(83)
    for n in (1, 2, 6):
        shape = (3, 5, 11, 2*n, 2*n)
        steps = np.eye(2*n)+.04*(rng.normal(size=shape)+1j*rng.normal(size=shape))
        s, p, l = cascade(steps)
        for ix in np.ndindex(shape[:2]):
            t = np.eye(2*n)
            for a in steps[ix]:
                t = a@t
            left = np.eye(2*n)
            incident = np.vstack([left[:n], t[n:]])
            outgoing = np.vstack([t[:n], left[n:]])
            np.testing.assert_allclose(s[ix]@incident, outgoing, atol=5.e-13, rtol=0.)
            np.testing.assert_allclose(p[ix]*np.exp(l[ix]), np.linalg.det(t[n:, n:]),
                                       atol=5.e-13, rtol=0.)


def test_lossless_and_long():
    # A flux-preserving barrier in two independent channels.
    c, b = np.cosh(.75), np.sinh(.75)
    t = np.kron([[c, b], [b, c]], np.eye(2))
    s, p, l = cascade(np.repeat(t[None], 1500, axis=0))
    np.testing.assert_allclose(s, np.kron([[0., 1.], [-1., 0.]], np.eye(2)), atol=1.e-12)
    np.testing.assert_allclose(s.conj().T@s, np.eye(4), atol=1.e-12)
    np.testing.assert_allclose(l, 2*(1500*.75-np.log(2)), rtol=1.e-12)
    np.testing.assert_allclose(p, 1.)


def test_invalid_or_singular():
    with pytest.raises(np.linalg.LinAlgError):
        cascade(np.zeros((1, 2, 2)))
    for a in (np.eye(2), np.zeros((2, 3, 3)), np.full((1, 2, 2), np.inf)):
        with pytest.raises(ValueError):
            cascade(a)
