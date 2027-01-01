"""Bidirectional stepping-stone estimates from independent power posteriors."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import simpson

from methods.paired_prediction.prediction import paired_prediction
from methods.shared_evidence.integrals import summarize


@dataclass(frozen=True)
class PathScores:
    # Rows run from beta=0 to beta=1. Columns use left and right draws.
    increments: np.ndarray
    mcse: np.ndarray
    peak: np.ndarray
    effective: np.ndarray
    integral: float


def power_path(beta, log_term, batch_size):
    """Estimate a log normalizer ratio for p_b proportional to p_0 * exp(b*l).

    log_term[i,c,d] is l evaluated at draw d of chain c targeting p_beta[i].
    Each end of every interval estimates the same signed log increment.
    """
    b, x = np.asarray(beta, float), np.asarray(log_term, float)
    if b.ndim != 1 or b.size < 2 or b[0] != 0 or b[-1] != 1 or not np.all(np.diff(b) > 0):
        raise ValueError("powers must increase strictly from 0 to 1")
    if x.ndim != 3 or not x.size or x.shape[0] != b.size or not np.isfinite(x).all():
        raise ValueError("need finite log terms by power, chain and draw")
    shift = x[0, 0, 0]
    y = x - shift
    rows = []
    for j, width in enumerate(np.diff(b)):
        pair = []
        for side, sign in enumerate((1, -1)):
            v = sign * width * y[j + side]
            scores = paired_prediction(np.stack((np.zeros_like(v), v), axis=2)[..., None], batch_size)
            eff = summarize(v.reshape(-1, 1)).ess[0]
            pair.append((width * shift + sign * scores.difference[1],
                         scores.mcse[1], scores.max_weight[1], eff))
        rows.append(pair)
    return PathScores(*np.moveaxis(np.asarray(rows), -1, 0),
                      float(shift + simpson(y.mean((1, 2)), x=b)))
