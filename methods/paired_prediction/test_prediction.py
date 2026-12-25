import numpy as np
import pytest

from prediction import paired_prediction


def test_joint_density_and_pairing():
    a = np.array([[1., 4.], [4., 1.], [2., 3.], [3., 2.]]) / 10
    b = np.array([[2., 2.], [1., 3.], [3., 1.], [5., 2.]]) / 10
    p = np.stack([a, b, 2*b], axis=1)
    q = paired_prediction(np.log(p[None]), 1)
    joint = p.prod(axis=-1)
    mean = joint.mean(axis=0)
    np.testing.assert_allclose(np.exp(q.log_density), mean)
    assert not np.isclose(mean[0], a.mean(axis=0).prod())
    np.testing.assert_allclose(q.difference, np.log(mean/mean[0]), atol=1e-14)
    centered = joint/mean - joint[:, :1]/mean[0]
    np.testing.assert_allclose(q.mcse, centered.std(axis=0, ddof=1)/2, atol=1e-14)
    np.testing.assert_allclose(q.max_weight, joint.max(axis=0)/joint.sum(axis=0))


def test_offsets_and_batches():
    rng = np.random.default_rng(339)
    x = rng.normal(size=(3, 8, 2, 3))
    x = np.concatenate([x, x[:, :, :1]+1.], axis=2)
    result = paired_prediction(x + np.array([900., -800., 1200.]), 4)
    groups = np.exp(x.sum(axis=-1)).reshape(6, 4, 3).mean(axis=1)
    cov = np.cov(groups, rowvar=False)/len(groups)
    grad = np.array([-1., 1., 0.])/groups.mean(axis=0)
    np.testing.assert_allclose(result.mcse[1], np.sqrt(grad@cov@grad), atol=1e-12)
    assert result.mcse[2] < 1e-12
    assert abs(result.difference[2]-3.) < 1e-12


def test_support_and_shape():
    x = np.zeros((2, 6, 2, 1))
    x[0, 0, 0, 0] = -np.inf
    assert np.isclose(paired_prediction(x, 3).difference[1], np.log(12/11))
    for n in [0, 4, -1]:
        with pytest.raises(ValueError):
            paired_prediction(x, n)
    for bad in [x[0], x[:, :, :1], x[:1], x * np.nan, np.full_like(x, -np.inf)]:
        with pytest.raises(ValueError):
            paired_prediction(bad, 6)
    x[:, :, 0] = -np.inf
    with pytest.raises(ValueError):
        paired_prediction(x, 3)
