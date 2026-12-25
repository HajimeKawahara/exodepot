"""Gaussian block predictions averaged over a finite set of mean and noise models."""
from typing import NamedTuple

import numpy as np
from scipy.linalg import solve_triangular

from methods.deleted_blocks.deletion import deleted_blocks
from methods.shared_evidence.integrals import summarize


class Grid(NamedTuple):
    log_joint: np.ndarray
    log_training_weights: np.ndarray
    log_scores: np.ndarray
    predictions: list


def predictive_grid(data, design, candidates, blocks, prior):
    """Evaluate fixed (mean, lower Cholesky) pairs with one common flat linear prior."""
    y, x, p = (np.asarray(a, dtype=float) for a in (data, design, prior))
    models, groups = list(candidates), list(blocks)
    if (p.shape != (len(models),) or not p.size or np.any(p <= 0.)
            or not np.isclose(p.sum(), 1., rtol=0., atol=1e-10)):
        raise ValueError("Supply a normalized positive prior on the grid.")
    if (y.ndim != 1 or x.ndim != 2 or x.shape[0] != y.size
            or not 0 < x.shape[1] < y.size):
        raise ValueError("Supply a vector and a common nonempty linear design.")
    joint, predictions = [], []
    for mean, chol in models:
        if np.shape(mean) != y.shape:
            raise ValueError("Each mean must match the data vector.")
        d = y - mean
        a = solve_triangular(chol, x, lower=True)
        b = solve_triangular(chol, d, lower=True)
        q, r = np.linalg.qr(a, mode="reduced")
        if np.linalg.cond(r) >= 1e8:
            raise ValueError("Remove redundant directions or rescale the design.")
        z = b - q @ (q.T @ b)
        volume = np.log(np.diag(chol)).sum() + np.log(abs(np.diag(r))).sum()
        joint.append(-.5 * (z @ z + (len(y)-x.shape[1])*np.log(2*np.pi)) - volume)
        predictions.append(deleted_blocks(d, x, chol, groups))
    lp = np.array([[item.logpdf for item in row] for row in predictions])
    joint = np.asarray(joint)
    # p(y_train|model) = p(y_all|model) / p(y_test|y_train,model).
    train = summarize((joint + np.log(p))[:, None] - lp)
    scores = summarize(train.log_weights + lp).log_z
    return Grid(joint, train.log_weights, scores, predictions)
