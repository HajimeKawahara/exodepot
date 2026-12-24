"""Optional nautilus-sampler 1.0.6 adapter, in unit prior coordinates."""

from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj

import numpy as np
from nautilus import Sampler
from scipy.special import logsumexp

from integrals import Estimate, split, summarize


@dataclass
class Run:
    evaluate: object
    sampler: Sampler
    shifts: np.ndarray
    points: np.ndarray
    marks: np.ndarray
    estimate: Estimate


@dataclass
class Pool:
    points: np.ndarray
    marks: np.ndarray
    estimate: Estimate
    share: np.ndarray
    delta_log_z: np.ndarray


def _read(sampler):
    if not sampler.explored or not sampler.discard_exploration or min(sampler.shell_n) <= 0:
        raise ValueError("need populated post-exploration shells")
    x, w, lp, blobs = sampler.posterior(return_blobs=True)
    values = np.column_stack([blobs[key] for key in blobs.dtype.names])
    return x, w, lp, values


def integrate(evaluate, shifts, ndim, *, seed, n_live, n_eff, checkpoint=None, restart=None):
    """Evaluate all terms once per draw. Resume only from a trusted completed run."""
    shifts = np.array(shifts, dtype=float, copy=True)
    if shifts.ndim != 1 or len(shifts) < 2 or not np.isfinite(shifts).all():
        raise ValueError("need at least two finite shifts")

    if not np.isfinite(n_eff) or n_eff <= 0:
        raise ValueError("expected a positive finite sampling goal")

    def target(x):
        terms, marks = (np.asarray(v, float) for v in evaluate(x))
        if terms.shape != shifts.shape or marks.ndim != 1 or not np.isfinite(marks).all():
            raise ValueError("expected matching likelihood vector and finite mark vector")
        lp = logsumexp(terms + shifts)
        if not np.isfinite(lp):
            raise ValueError("proposal log likelihood must be finite")
        return (float(lp), *terms, *marks)

    path = None if checkpoint is None else Path(checkpoint)
    if path is not None and path.exists():
        raise FileExistsError("choose a fresh checkpoint path")
    if restart is not None:
        if path is None:
            raise ValueError("restart requires a fresh output checkpoint")
        with Path(restart).open("rb") as src, path.open("xb") as dst:
            copyfileobj(src, dst)

    sampler = Sampler(
        lambda x: x,
        target,
        n_dim=ndim,
        n_live=n_live,
        n_batch=100,
        seed=seed,
        filepath=path,
        resume=restart is not None,
    )
    if restart is not None:
        x, _, lp, values = _read(sampler)
        for i in np.linspace(0, len(x) - 1, min(15, len(x)), dtype=int):
            np.testing.assert_allclose(
                target(x[i]),
                np.r_[lp[i], values[i]],
                rtol=1e-12,
                atol=1e-9,
                err_msg="restart mismatch",
            )
    done = sampler.run(f_live=0.005, n_eff=n_eff, discard_exploration=True)
    if not done or sampler.n_eff < n_eff:
        raise RuntimeError("proposal sampling goal was missed")
    x, w, lp, values = _read(sampler)
    terms = values[:, : len(shifts)]
    np.testing.assert_allclose(logsumexp(terms + shifts, axis=1), lp, atol=1e-9, rtol=0)
    result = split(terms, shifts, w, sampler.log_z)
    return Run(evaluate, sampler, shifts, x, values[:, len(shifts) :], result)


def pool(*runs):
    """Balance independent post-exploration runs of the same fixed function."""
    if len(runs) < 2 or not all(isinstance(r, Run) for r in runs):
        raise ValueError("supply at least two individual runs")
    if any(
        r.evaluate is not runs[0].evaluate
        or r.shifts.shape != runs[0].shifts.shape
        or r.points.shape[1] != runs[0].points.shape[1]
        for r in runs
    ):
        raise ValueError("use the same prior transform, terms and marks callback")
    points = np.concatenate([r.points for r in runs])
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("runs must have disjoint draws")

    contributions = []
    for i, run in enumerate(runs):
        x, w, lp, values = _read(run.sampler)
        np.testing.assert_array_equal(x, run.points)
        np.testing.assert_array_equal(values[:, len(run.shifts) :], run.marks)
        terms = values[:, : len(run.shifts)]
        np.testing.assert_allclose(logsumexp(terms + run.shifts, axis=1), lp, rtol=0, atol=1e-9)
        densities = []
        for j, other in enumerate(runs):
            s = other.sampler
            idx = s.shell_association(x)
            if (idx < 0).any():
                raise ValueError("a draw lies outside a run's shells")
            if i == j:
                expected = np.repeat(np.arange(len(s.shell_n)), s.shell_n)
                np.testing.assert_array_equal(idx, expected)
            densities.append((np.log(s.shell_n) - s.shell_log_v)[idx])
        np.testing.assert_allclose(w, lp - densities[i] - run.sampler.log_z, rtol=0, atol=1e-8)
        contributions.append(terms - logsumexp(densities, axis=0)[:, None])

    result = summarize(np.concatenate(contributions))
    shares = np.exp([logsumexp(a, axis=0) - result.log_z for a in contributions])
    deltas = np.stack([r.estimate.log_z - result.log_z for r in runs])
    return Pool(points, np.concatenate([r.marks for r in runs]), result, shares, deltas)
