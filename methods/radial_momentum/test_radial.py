from math import exp, hypot, isclose

import pytest
from scipy.integrate import quad

from radial import chord, radial_loss


def exact(b, a, c, depth, loss, column=False):
    def integral(f):
        return quad(f, 0, 1, epsabs=1e-13, epsrel=1e-12)[0]

    def mu(u):
        x = a + u * (c - a)
        return x / hypot(x, b) ** (3 if column else 1)

    def weight(u):
        return exp(-depth * u)

    return loss * integral(lambda u: mu(u) * weight(u)) / integral(weight)


def test_geometry_bound():
    for b, a, c in [(1, -0.9, 0.1), (2, 0.1, 0.2), (0.1, -2, -1.9)]:
        geo = chord(b, a, c)
        for t in [-10, -0.25, -1e-7, 0, 0.24, 0.25, 3, 100]:
            for f, r in [(1, 0.5), (-1, 2), (-4, -2)]:
                target = exact(b, a, c, t, f) - exact(b, c, a, t, r)
                got, err = radial_loss(geo, t, f, r)
                assert abs(got - target) <= err + 3e-14
                if t == 0:
                    assert abs(got - target) < 2e-14


def test_radial_and_tangent_rays():
    for t in [0, 2, 1e6]:
        assert radial_loss(chord(0, 2, 3), t, 5, 9)[0] == -4
        assert radial_loss(chord(0, -3, -2), t, 5, 9)[0] == 4
    got, err = radial_loss(chord(1, -1, 1), 1e12, 3, 3)
    assert isclose(got, -6 / 2**0.5)
    assert err < 1e-9


def test_reflection_and_subdivision():
    a, b, c = -0.7, 1, 0.4
    t = 4
    target = exact(b, a, c, t, 1)
    for count in [1, 4, 16]:
        result = bound = 0.0
        for i in range(count):
            l = a + (c - a) * i / count
            r = a + (c - a) * (i + 1) / count
            loss = exp(-t * i / count) * (1 - exp(-t / count)) / (1 - exp(-t))
            y, z = radial_loss(chord(b, l, r), t / count, loss, 0)
            assert (y, z) == radial_loss(chord(b, -r, -l), t / count, 0, loss)
            result += y
            bound += z
        assert abs(result - target) < bound
        assert bound < 0.06 / count**3


def test_pressure_integral():
    for b, a, c in [(0, 1, 1.6), (0.8, -0.2, 0.1), (1.5, -1.2, -1.1)]:
        for t in [-3, 0, 2, 30]:
            y, err = radial_loss(chord(b, a, c, column=True), t, 1, -3)
            target = exact(b, a, c, t, 1, True) - exact(b, c, a, t, -3, True)
            assert abs(y - target) <= err + 1e-14
            z = radial_loss(chord(3 * b, 3 * a, 3 * c, column=True), t, 1, -3)
            assert isclose(z[0] * 9, y, abs_tol=3e-15)
            assert isclose(z[1] * 9, err)


def test_invalid():
    for args in [(0, 0, 2), (0, -1, 1), (2, 1, 1), (-1, 0, 1), (1, 0, float("inf"))]:
        with pytest.raises(ValueError):
            chord(*args)
    with pytest.raises(ValueError):
        radial_loss(chord(1, 0, 1), float("nan"), 1, 1)
