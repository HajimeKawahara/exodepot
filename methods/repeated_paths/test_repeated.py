import numpy as np
import pytest

from methods.repeated_paths.repeated import pack_paths


def test_two_sided_sweep():
    # Scaled exit intensities and unnormalized sums of local entrance intensities.
    i = np.array([[2, 1, 2], [2, 1, 2], [2, 1, 2], [0, 2, -1], [0, 0, 0]])
    d = np.array([[1., 3., 1.], [1., 3., 1.], [1., 3., 1.], [2., 1., np.nan], [1., 1., 1.]])
    b = np.array([[3., 0.], [3., 0.], [3., 7.], [1., 2.], [1., 4.]])
    n = np.array([3, 3, 3, 2, 0])
    s = np.arange(1., 16.).reshape(i.shape)
    w = np.arange(5.)**2 + 1.
    p = pack_paths(i, d, n, s, b, w)
    assert len(p.layer) == 3 and len(p.weight) == 4 and len(p.segment) == 8
    for sign in (-1, 1):
        def sweep(paths):
            out = 0.
            field = np.zeros(3)
            for layer, length, sample, initial, weight in paths:
                f = initial[int(sign == -1)]
                for l, x, a in list(zip(layer, length, sample))[::sign]:
                    field[l] += a*f
                    transmission = np.exp(-x*(l + 0.1))
                    f = f*transmission + l*(1. - transmission)
                out += weight*f
            return np.r_[out, field]
        plain = sweep((i[k, :m], d[k, :m], s[k, :m], b[k], w[k]) for k, m in enumerate(n))
        def packed():
            for k, (lo, hi) in enumerate(zip(p.offset, p.offset[1:])):
                j = p.segment[lo:hi]
                yield p.layer[j], p.length[j], p.sample[lo:hi], p.boundary[k], p.weight[k]
        np.testing.assert_allclose(sweep(packed()), plain, rtol=1.e-14)


def test_distinct_lengths_and_padding():
    d = np.array([[1., 0.], [np.nextafter(1., 2.), 0.], [1., np.nan]])
    p = pack_paths([[0, 0]]*3, d, [1]*3, d, [[0]]*3, [2., 3., 5.])
    assert len(p.length) == 2
    np.testing.assert_array_equal(sorted(p.weight), [3., 7.])
    z = pack_paths([[-1]], [[np.nan]], [0], [[np.nan]], [[1.]], [1.])
    assert not z.segment.size and list(z.offset) == [0, 0]


def test_validation():
    valid = [[[1]], [[1.]], [1], [[2.]], [[5.]], [1.]]
    for k, bad in [(0, [[-1]]), (1, [[np.nan]]), (1, [[-1.]]), (2, [2]),
                   (2, [0.5]), (3, [3.]), (4, [0.]), (5, [1j])]:
        args = valid.copy()
        args[k] = bad
        with pytest.raises(ValueError):
            pack_paths(*args)
