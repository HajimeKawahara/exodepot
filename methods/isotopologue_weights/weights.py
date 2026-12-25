"""Mole fractions and multipliers for mixed line-intensity conventions."""
from typing import NamedTuple
import numpy as np


class Partition(NamedTuple):
    fractions: np.ndarray
    weights: np.ndarray


def partition(reference, relative, preweighted):
    """Redistribute each row's fixed abundance share on the final axis.

    relative gives the relative change of each component's number ratio
    to the others. preweighted is a boolean mask indicating intensities
    already weighted by that component of reference.
    """
    f, r, mask = map(np.asarray, (reference, relative, preweighted))
    if (f.ndim < 1 or f.shape[-1] < 2 or not f.size or r.shape != f.shape
            or mask.shape != f.shape or mask.dtype.kind != "b"
            or f.dtype.kind not in "fiu" or r.dtype.kind not in "fiu"):
        raise ValueError("Supply equal shaped real arrays and a boolean mask")
    f, r = f.astype(float), r.astype(float)
    share = f.sum(-1, keepdims=True)
    if (not np.isfinite(f).all() or not np.isfinite(r).all()
            or (f <= 0.).any() or (share > 1. + 1.e-14).any()
            or (r < 0.).any() or (r.max(-1) == 0.).any()):
        raise ValueError("Invalid fractions or relative abundances")
    # A common rescaling of all relative changes has no physical effect.
    with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
        a = f * (r / r.max(-1, keepdims=True))
        amounts = (a / a.sum(-1, keepdims=True)) * share
        weights = amounts / np.where(mask, f, 1.)
    return Partition(amounts, weights)
