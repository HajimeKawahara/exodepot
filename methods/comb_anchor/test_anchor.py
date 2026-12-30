import numpy as np
import pytest

from anchor import comb_scores


SCALE = dict(spacing_hz=13.5e9, origin_hz=2.2e9, sigma_kms=0.45)


def vacuum(m):
    return 2.99792458e17 / (13.5e9 * np.asarray(m) + 2.2e9)


def test_full_scan():
    m = np.array([38901.21, 38914.6, 38929.58, 38994.0, 39005.1])
    offsets = np.arange(-12, 13)
    # Omit one peak, add unrelated lines and perturb the other four by small velocities.
    atlas = np.sort(np.r_[552., 569.25, vacuum(m[1:] - 4) * [1.000001, 1., 0.9999995, 1.]])
    scores, v = comb_scores(m, offsets, atlas, **SCALE)
    all_v = 299792.458 * np.log(vacuum(m + offsets[:, None])[:, :, None] / atlas)
    closest = np.take_along_axis(all_v, abs(all_v).argmin(axis=2, keepdims=True), axis=2)
    np.testing.assert_allclose(v, closest[:, :, 0], atol=1e-8, rtol=0)
    np.testing.assert_allclose(scores, np.exp(-0.5 * (closest / 0.45)**2).sum((1, 2)), atol=1e-8, rtol=0)
    assert offsets[scores.argmax()] == -4
    assert v[8, 1] < 0 < v[8, 3]


def test_ambiguous_and_outside():
    scores, v = comb_scores([40123.5], [0, 1, -1, 2], vacuum([40124.5, 40123.5]), **SCALE)
    np.testing.assert_allclose(scores, [1, 1, 0, 0], atol=1e-12)
    assert v[2, 0] > 0 > v[3, 0]


@pytest.mark.parametrize("m,n,w", [
    ([], [1], [900]), ([1], [0.5], [900]), ([1], [1, 1], [900]),
    ([1], [0], [900, 800]), ([np.nan], [0], [900]), ([1], [-2], [900]),
])
def test_invalid(m, n, w):
    with pytest.raises(ValueError):
        comb_scores(m, n, w, **SCALE)


@pytest.mark.parametrize("width", [0, np.inf, [1, 2]])
def test_width(width):
    with pytest.raises(ValueError):
        comb_scores([30000, 30100], [0], [700], **dict(SCALE, sigma_kms=width))
