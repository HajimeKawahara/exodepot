"""Gaussian predictions after deleting selected rows of a linear fit."""
from typing import NamedTuple

import jax
import numpy as np
from orthramp import factorize
from scipy.linalg import cho_factor, cho_solve, eigvalsh, solve_triangular


class Prediction(NamedTuple):
    error: np.ndarray
    covariance: np.ndarray
    chi2: float
    logpdf: float


def deleted_blocks(residual, design, cholesky, blocks, *, rtol=1e-10):
    """Return one left-out prediction error and joint score per index array.

    residual is data minus a fixed reference mean. Each column of design
    has a free coefficient. cholesky is lower triangular in the same row
    order. The covariance and design must be fixed across deletions.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Enable JAX x64 for the projection.")
    y, x, l = [np.asarray(a, dtype=float) for a in (residual, design, cholesky)]
    n = y.size
    if y.shape != (n,) or x.ndim != 2 or x.shape[0] != n or l.shape != (n, n):
        raise ValueError("Incompatible residual, design or Cholesky shape.")
    groups = [np.asarray(g) for g in blocks]
    if not groups or not 0 < rtol < 1:
        raise ValueError("Supply blocks and a relative precision threshold in (0,1).")
    for g in groups:
        if (g.ndim != 1 or not g.size or g.dtype.kind not in "iu"
                or np.any(g < 0) or np.any(g >= n) or np.unique(g).size != g.size):
            raise ValueError("Each block requires distinct in-range integer indices.")
    rows = np.unique(np.concatenate([g.astype(np.intp) for g in groups]))
    e = np.zeros((n, len(rows)))
    e[rows, np.arange(len(rows))] = 1.
    op = factorize(x, cholesky=l)
    projected = np.asarray(op.apply(e))
    score = projected.T @ np.asarray(op.apply(y))
    precision = projected.T @ projected
    raw = solve_triangular(l, e, lower=True)
    known = raw.T @ raw
    results = []
    for g in groups:
        i = np.searchsorted(rows, g)
        ix = np.ix_(i, i)
        p = precision[ix]
        # The retained rows must still constrain the held-out predictions.
        if eigvalsh(p, known[ix], subset_by_index=[0, 0])[0] <= rtol:
            raise ValueError("Deletion loses a required direction or is ill-conditioned.")
        factor = cho_factor(p, lower=True)
        cov = cho_solve(factor, np.eye(len(i)))
        err = cho_solve(factor, score[i])
        chi2 = float(err @ score[i])
        logdet = 2 * np.log(np.diag(factor[0])).sum()
        logpdf = .5 * (logdet - len(i) * np.log(2 * np.pi) - chi2)
        results.append(Prediction(err, cov, chi2, float(logpdf)))
    return results
