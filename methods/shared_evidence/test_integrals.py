import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import logsumexp, ndtr

from integrals import split


def test_discrete_prior():
    prior = np.log([0.1, 0.2, 0.7])
    ll = np.array([[-1.0, -np.inf], [-3.0, -602.0], [-9.0, -601.0]])
    truth = logsumexp(prior[:, None] + ll, axis=0)
    posterior = np.exp(prior[:, None] + ll - truth)
    for shift in ([0, 600], [-800, 990]):
        proposal = prior + logsumexp(ll + shift, axis=1)
        z = logsumexp(proposal)
        out = split(ll, shift, proposal - z, z)
        assert_allclose(out.log_z, truth, rtol=0, atol=1e-12)
        assert_allclose(np.exp(out.log_weights), posterior, atol=1e-12)
        assert_allclose(out.ess, 1 / (posterior**2).sum(0))
        assert_allclose(out.peak, posterior.max(0))


def test_missing_support_and_normalization():
    with pytest.raises(ValueError, match="positive"):
        split([[0.0, -np.inf]], [0.0, 0.0], [0.0], 0.0)
    with pytest.raises(ValueError, match="normalized"):
        split([[0.0, 0.0]], [0.0, 0.0], [1.0], 0.0)


def test_checkpoint_and_pool(tmp_path):
    pytest.importorskip("nautilus")
    from nautilus_runs import integrate, pool

    mu = np.array([[0.2, 0.3], [0.7, 0.8], [0.21, 0.3]])
    sigma = np.array([0.055, 0.08, 0.065])
    offset = 600.0 * np.arange(3)
    width = sigma[:, None]
    exact = np.log(
        np.sqrt(2 * np.pi) * width * (ndtr((1 - mu) / width) - ndtr(-mu / width))
    ).sum(axis=1)

    def evaluate(x):
        return -0.5 * ((x - mu) ** 2).sum(axis=1) / sigma**2 - offset, x

    src = tmp_path / "initial.h5"
    initial = integrate(evaluate, offset, 2, seed=42, n_live=150, n_eff=1, checkpoint=src)
    with pytest.raises(AssertionError, match="restart mismatch"):
        integrate(
            evaluate,
            offset + 1,
            2,
            seed=42,
            n_live=150,
            n_eff=1,
            restart=src,
            checkpoint=tmp_path / "mismatch.h5",
        )
    a = integrate(
        evaluate,
        offset,
        2,
        seed=42,
        n_live=150,
        n_eff=1600,
        restart=src,
        checkpoint=tmp_path / "continued.h5",
    )
    assert a.sampler.n_like > initial.sampler.n_like
    b = integrate(evaluate, offset + [2.0, -1.0, 0.0], 2, seed=43, n_live=150, n_eff=1600)
    with pytest.raises(ValueError, match="disjoint"):
        pool(initial, a)
    mix = pool(a, b)
    for run in (a, b, mix):
        assert_allclose(run.marks, run.points)
        assert_allclose(np.exp(run.estimate.log_weights).sum(axis=0), 1.0)
        error = run.estimate.log_z + offset - exact
        print("log integral errors in nats", error)
        assert_allclose(error, 0.0, atol=0.14)
    assert_allclose(mix.share.sum(axis=0), 1.0)
    assert_allclose(mix.delta_log_z[0], a.estimate.log_z - mix.estimate.log_z)
    b.evaluate = lambda x: evaluate(x)
    with pytest.raises(ValueError, match="same prior"):
        pool(a, b)
