import numpy as np
import pytest

from ring_quadrature import ring_quadrature


def test_uniform_two_harmonics():
    phi = 2*np.pi * np.r_[np.arange(9)/9, np.arange(13)/13]
    labels = np.repeat([2, -1], [9, 13])
    v = np.array([2., -1., 0.5, 3.])
    a, b = ring_quadrature(labels, phi, v)
    angle = phi[:, None] * [1, 2]
    direct = np.cos(angle) @ v[::2] + np.sin(angle) @ v[1::2]
    control = np.sin(angle) @ v[::2] - np.cos(angle) @ v[1::2]
    for row, label in enumerate([-1, 2]):
        mask = labels == label
        scale = np.linalg.norm(v)*np.sqrt(mask.sum()/2)
        np.testing.assert_allclose(a[row], mask*direct/scale, rtol=0, atol=2e-15)
        np.testing.assert_allclose(b[row], mask*control/scale, rtol=0, atol=2e-15)


def test_aliasing_and_uneven_sampling():
    phi = np.r_[np.arange(4)*np.pi/2, 0.1, 0.2, 0.7, 1., 2.3, 4.8]
    labels = np.repeat([0, 1], [4, 6])
    a, b = ring_quadrature(labels, phi, [1., 0., 2., 1.])
    controls = np.vstack((a, b))
    np.testing.assert_allclose(controls @ controls.T, np.eye(4), rtol=0, atol=2e-15)
    np.testing.assert_allclose(controls @ np.eye(2)[labels], 0., atol=2e-15)
    y = np.sin(phi) + 2*np.sin(2*phi) - np.cos(2*phi)
    for i in range(2):
        x = np.column_stack((np.ones(len(phi)), a[i]))[labels == i]
        u = y[labels == i]
        residual = u - x @ np.linalg.lstsq(x, u, rcond=None)[0]
        np.testing.assert_allclose(b[i, labels == i], residual/np.linalg.norm(residual),
                                   rtol=0, atol=2e-15)


def test_reject_unresolved_pair():
    phi = np.arange(4)*np.pi/2
    for v in ([1.], [np.nan, 0.], [0., 0., 1., 0.], [0., 0.]):
        with pytest.raises(ValueError):
            ring_quadrature(np.zeros(4), phi, v)
    with pytest.raises(ValueError):
        ring_quadrature([1, 1, 2, 2], phi, [1., 0.])
