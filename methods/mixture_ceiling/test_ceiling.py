from fractions import Fraction as Q

import pytest

from methods.mixture_ceiling.ceiling import bound


def simple(**changes):
    x = dict(g=[1, 0], h=[[1, 0], [0, 0]], residual=[[1], [0]],
             center=[1, 3], contrast=[Q(3, 4)], factor=[[4], [0]], scale=4)
    return bound(**dict(x, **changes))


def test_active_limit():
    # Gain x - x^2/2 on [0, 1/4].
    b = simple()
    assert b.error == 0 and b.price == Q(3, 4)
    assert b.at(Q(1, 4)) == Q(7, 32)
    assert simple(contrast=[-1]).at(0) >= 0


def test_inexact_factor_and_indefinite():
    b = simple(h=[[1, 0], [0, Q(-1, 100)]])
    assert b.error == Q(1, 100) and b.at(0) >= Q(1, 200)
    for k in range(21):
        x = Q(k, 20)
        assert b.at(x) >= x-x*x/2+(1-x)**2/200
    assert simple(factor=[[3], [0]]).error == Q(7, 16)


def test_binary_numbers():
    b = bound([.3], [[.2]], [[]], [1], [], [[1]], 2)
    assert b.at(0) >= Q(.3)-Q(.2)/2
    assert b.error == Q(1, 4)-Q(.2)


@pytest.mark.parametrize("change", [
    dict(h=[[1, 1], [0, 1]]), dict(center=[1, -1]), dict(center=[0, 0]),
    dict(scale=0), dict(factor=[[1], [.5]]), dict(factor=[[1], []]),
    dict(residual=[[], [0]]), dict(contrast=[1, 0]), dict(g=[])
])
def test_invalid(change):
    with pytest.raises(ValueError):
        simple(**change)


def test_invalid_limit():
    with pytest.raises(ValueError):
        simple().at(-1)
