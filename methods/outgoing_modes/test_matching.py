import numpy as np
import pytest
from matching import match


def check(steps, cut, solution=False):
    m = match(steps, cut)
    assert len(m.left) == cut+1 and len(m.right) == len(steps)-cut+1
    for x, part in [(m.left, steps[:cut]), (m.right, steps[cut:])]:
        np.testing.assert_allclose((part@x[:-1, :, None])[..., 0], x[1:], atol=2.e-12)
    d = len(m.left[0])//2
    np.testing.assert_allclose(m.left[0, :d], 0., atol=2.e-12)
    np.testing.assert_allclose(m.right[-1, d:], 0., atol=2.e-12)
    if solution:
        assert m.mismatch < 1.e-12
        np.testing.assert_allclose(m.left[-1], m.right[0], atol=2.e-12)
        assert max(np.linalg.norm(x, axis=1).max() for x in [m.left, m.right]) > .99
    return m


def test_determinant():
    rng = np.random.default_rng(174)
    for n in [1, 4, 7]:
        shape = (8, 2*n, 2*n)
        steps = np.eye(2*n)+.08*(rng.normal(size=shape)+1j*rng.normal(size=shape))
        ref = np.linalg.multi_dot(steps[::-1])
        for cut in range(9):
            m = check(steps, cut)
            np.testing.assert_allclose(m.phase*np.exp(m.logabs),
                                       np.linalg.det(ref[n:, n:]), atol=1.e-12, rtol=0.)


def test_pole_and_control():
    steps = np.repeat(np.eye(4, dtype=complex)[None], 7, axis=0)
    steps[4, [0, 2]] = steps[4, [2, 0]]*1j
    for cut in range(8):
        m = check(steps, cut, True)
        assert abs(m.phase*np.exp(m.logabs)) < 1.e-13
    steps[4, 2, 2] = .1
    assert match(steps).mismatch > .01


def test_long_stack():
    a = np.repeat(np.diag([.5, 2.])[None], 1500, axis=0)
    m = check(a, 750)
    np.testing.assert_allclose(m.logabs, 1500*np.log(2.), atol=1.e-9, rtol=0.)
    assert m.mismatch == 1.
    a[750] = [[0., 1.], [1., 0.]]
    check(a, 751, True)


def test_bad_input():
    for a in (np.eye(2), np.empty((0, 2, 2)), np.ones((1, 3, 3)), np.full((1, 2, 2), np.nan)):
        with pytest.raises(ValueError):
            match(a)
    for k in [-1, 2, .5]:
        with pytest.raises(ValueError):
            match([np.eye(2)], k)
    with pytest.raises(np.linalg.LinAlgError):
        match(np.zeros((1, 2, 2)))
