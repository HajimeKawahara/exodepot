"""Gaussian updates of weighted draws using conditional spectral contrasts."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp


def directions(basis, differences, *, rtol=1e-12):
    """Matched filters from a white contrast basis and row-wise model differences."""
    t, delta = (np.asarray(a, float) for a in (basis, differences))
    if t.ndim != 2 or delta.ndim != 2 or t.shape[1] != delta.shape[1]:
        raise ValueError("expected two matrices with the same native pixel axis")
    if not np.isfinite(t).all() or not np.isfinite(delta).all() or not 0 < rtol < 1:
        raise ValueError("check finite basis, differences and tolerance")
    response = delta @ t.T
    norm = np.linalg.norm(response, axis=1)
    scale = np.linalg.norm(delta, axis=1) * np.linalg.norm(t)
    if (norm <= rtol * scale).any():
        raise ValueError("a model difference has no resolved contrast")
    return (response / norm[:, None]) @ t


@dataclass(frozen=True)
class Update:
    log_change: float
    log_weights: np.ndarray
    ess: float
    peak: float
    kl: float | None


def _normalize(weights, size):
    w = np.asarray(weights, float)
    if w.shape != (size,) or not np.isfinite(logsumexp(w)):
        raise ValueError("need one log weight per draw and positive finite total weight")
    return w - logsumexp(w)


def _logpdf(residual, cov, idx):
    if not len(idx):
        return np.zeros(len(residual))
    c = cov[np.ix_(idx, idx)]
    if not np.allclose(c, c.T, rtol=1e-12, atol=0) or (np.diag(c) <= 0).any():
        raise ValueError("expected symmetric covariance and positive variances")
    sd = np.sqrt(np.diag(c))
    correlation = c / sd[:, None] / sd
    if np.linalg.eigvalsh(correlation)[0] <= 1e-12:
        raise ValueError("dependent contrasts or invalid covariance")
    root = np.linalg.cholesky(c)
    white = solve_triangular(root, residual[:, idx].T, lower=True)
    norm = np.log(np.diag(root)).sum() + 0.5 * len(idx) * np.log(2 * np.pi)
    return -0.5 * np.sum(white**2, axis=0) - norm


def update(
    log_weights,
    observed,
    predictions,
    covariance,
    *,
    keep=None,
    from_full=False,
    reference=None,
):
    """Condition base draws on a subset, or remove its complement from full draws."""
    y, pred, c = (np.asarray(a, float) for a in (observed, predictions, covariance))
    if y.ndim != 1 or pred.ndim != 2 or pred.shape[1] != len(y) or c.shape != (len(y), len(y)):
        raise ValueError("check observations, draw by contrast predictions and covariance")
    if not all(np.isfinite(a).all() for a in (y, pred, c)):
        raise ValueError("observations, predictions and covariance must be finite")
    all_idx = np.arange(len(y))
    idx = all_idx if keep is None else np.asarray(keep)
    if idx.ndim != 1 or (idx.size and idx.dtype.kind not in "iu"):
        raise ValueError("keep must be a vector of column indices")
    if len(np.unique(idx)) != len(idx) or (idx < 0).any() or (idx >= len(y)).any():
        raise ValueError("expected distinct in-range contrast indices")
    residual = y - pred
    factor = _logpdf(residual, c, idx)
    if from_full:
        factor -= _logpdf(residual, c, all_idx)
    raw = _normalize(log_weights, len(pred)) + factor
    change = logsumexp(raw)
    lw = _normalize(raw, len(pred))
    w = np.exp(lw)
    kl = None
    if reference is not None:
        ref = _normalize(reference, len(pred))
        use = np.isfinite(ref)
        kl = np.exp(ref[use]) @ (ref[use] - lw[use])
    return Update(change, lw, 1 / (w @ w), w.max(), kl)
