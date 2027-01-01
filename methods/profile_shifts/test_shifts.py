import numpy as np
import pytest

from methods.profile_shifts.shifts import prepare


def evaluate(t):
    return ((1 - t.fraction[..., None]) * t.profiles[..., t.lower, :]
            + t.fraction[..., None] * t.profiles[..., t.lower + 1, :])


def test_nonuniform_grid_and_opposite_views():
    v = np.array([-2., -0.7, 0., 0.7, 2.])
    x = np.linspace(-3., 3., 9)
    w = np.array([1., 2., 3., 3., 2., 3., 3., 2., 1.])
    # Two widths, a non-unit static area, a slightly asymmetric evaluation.
    raw = (1. + x * 1.e-8) / (1. + ((x - v[:, None]) / np.array([0.4, 1.2])[:, None, None])**2)
    rv = np.array([[-2., -1.3, 0.], [2., 1.3, 0.]])
    ref = raw[:, 2].copy()
    ref[:, 5:] = ref[:, 3::-1]
    t = prepare(v, w, raw, rv, reference=ref)
    a = evaluate(t)
    assert a.shape == (2, 2, 3, 9)
    np.testing.assert_allclose(a[:, 0], a[:, 1, :, ::-1], atol=1e-15)
    np.testing.assert_allclose(a @ w, np.broadcast_to((ref @ w)[:, None, None], a.shape[:-1]))
    np.testing.assert_array_equal(t.profiles[:, 2], ref)
    np.testing.assert_array_equal(a[:, 1, 0], t.profiles[:, -1])
    assert np.max(abs(t.factor - 1)) > 0.01
    np.testing.assert_allclose((1 - t.fraction) * v[t.lower] + t.fraction * v[t.lower + 1], rv)


def test_piecewise_linear_and_normalized():
    raw = [[6., 2.], [1., 1.], [2., 6.]]
    t = prepare([-1, 0, 1], [0.5, 0.5], raw, [-0.25, 0, 0.25])
    np.testing.assert_allclose(evaluate(t), [[1.125, .875], [1., 1.], [.875, 1.125]])
    np.testing.assert_allclose(t.factor, [.25, 1., .25])
    assert np.all(np.isfinite(prepare([-1, 0, 1], [1, 1], raw, 1.).profiles))


@pytest.mark.parametrize("change", [
    dict(shifts=[1.1]), dict(shifts=[np.nan]), dict(weights=[2., 1.]),
    dict(weights=[-1., -1.]), dict(nodes=[-2., 0., 1.]), dict(nodes=[1., 0., -1.]),
    dict(nodes=[-1., 1.]), dict(profiles=np.zeros((3, 2))),
    dict(profiles=-np.ones((3, 2))), dict(reference=[1., 2.]),
    dict(reference=[.1, .1]), dict(reference=np.ones(5)),
])
def test_invalid(change):
    args = dict(nodes=[-1., 0., 1.], weights=[1., 1.],
                profiles=[[.2, .8], [1., 1.], [.8, .2]], shifts=[.3])
    with pytest.raises(ValueError):
        prepare(**{**args, **change})
