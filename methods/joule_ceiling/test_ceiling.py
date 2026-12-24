import numpy as np
import pytest

from ceiling import ceiling


def test_force_and_current():
    # Solve both charge equations in a neutral rest frame. Search over
    # orientations of a unit current, reducing the amplitude at the force cap.
    theta = np.linspace(0., np.pi/2, 2001)
    rng = np.random.default_rng(10)
    for a, d, p, b, v, f in np.exp(rng.uniform(-2., 2., (50, 6))):
        power, transverse = ceiling(a, d, p, b, v, f)
        ang = np.append(theta, np.arcsin(min(transverse/v, 1.)))
        j = np.sin(ang)
        mag = np.minimum(v, f/(b*np.maximum(j, 1.e-30)))
        current = mag[None, :]*np.array([j, 0.*j, np.cos(ang)])
        C = np.array([[0., -b, 0.], [b, 0., 0.], [0., 0., 0.]])
        I = np.eye(3)
        A = np.block([[(a+p)*I+C, -p*I, -I], [-p*I, (d+p)*I-C, I],
                      [I, -I, 0*I]])
        rhs = np.vstack((np.zeros((6, len(ang))), current))
        u, w, field = np.split(np.linalg.solve(A, rhs), 3)
        loss = np.sum(a*u*u + d*w*w + p*(u-w)**2, axis=0)
        np.testing.assert_allclose(loss, np.sum(field*current, axis=0), rtol=2.e-12)
        assert np.max(np.linalg.norm(a*u+d*w, axis=0)) <= f+1.e-11
        np.testing.assert_allclose([loss[-1], max(loss)], power, rtol=2.e-12)


def test_broadcast():
    power, t = ceiling(2., 2., 3., [0., 1., -2.], 2., 3.)
    np.testing.assert_allclose(power, [16., 17., 18.25])
    np.testing.assert_allclose(t, [0., 2., 1.5])
    assert ceiling(1., 0., 0., 3., 1., 0.) == (0., 0.)
    assert ceiling(0., 1., 1., 3., 0., 1.) == (0., 0.)


def test_bad_inputs():
    for args in [(0, 0, 0, 1, 1, 1), (1, 0, 2, np.nan, 2, 1),
                 (1, -2, 3, 0, 1, 1), (1, 2, 3, 0, 1, -1),
                 (1, 2, 3, 1j, 1, 1)]:
        with pytest.raises(ValueError):
            ceiling(*args)
