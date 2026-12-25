"""One joint Monte Carlo test for heterogeneous, dependent diagnostics."""
from typing import NamedTuple

import numpy as np
from scipy.stats import rankdata


class Tails(NamedTuple):
    marginal: np.ndarray
    adjusted: np.ndarray
    global_p: float


def simultaneous(scores, tails="upper"):
    """Row zero is measured. Remaining rows are joint exchangeable simulations."""
    x = np.asarray(scores)
    if (x.ndim != 2 or len(x) < 2 or x.shape[1] == 0
            or x.dtype.kind not in "uif" or not np.isfinite(x).all()):
        raise ValueError("expected a finite real score matrix with at least two rows")
    sides = np.broadcast_to(tails, (x.shape[1],))
    if not np.isin(sides, ["upper", "lower", "two"]).all():
        raise ValueError("use upper, lower or two for each score")
    n = len(x)
    lo = rankdata(x, method="max", axis=0)
    hi = n + 1 - rankdata(x, method="min", axis=0)
    both = rankdata(np.minimum(lo, hi), method="max", axis=0)
    ranks = np.where(sides == "two", both, np.where(sides == "lower", lo, hi))
    extreme = np.sort(ranks.min(axis=1))
    adjusted = np.searchsorted(extreme, ranks[0], side="right") / n
    return Tails(ranks[0] / n, adjusted, float(adjusted.min()))
