"""Predictive log density ratios from paired chains of a shared training fit."""
from dataclasses import dataclass
from operator import index

import numpy as np

from methods.shared_evidence.integrals import summarize


@dataclass(frozen=True)
class Prediction:
    log_density: np.ndarray
    difference: np.ndarray
    mcse: np.ndarray
    max_weight: np.ndarray


def paired_prediction(log_likelihood, batch_size):
    """Score a joint test set and compare every alternative with column zero.

    Axes are chain, draw, alternative, conditionally independent test block.
    Use equal-weight stationary draws. Each chain must split into whole batches.
    The delta-method MCSE is approximate even for independent batches.
    """
    x = np.asarray(log_likelihood, dtype=float)
    if x.ndim != 4 or not x.size or x.shape[2] < 2:
        raise ValueError("need four nonempty axes and at least two alternatives")
    if isinstance(batch_size, (bool, np.bool_)):
        raise TypeError("expected an integer batch size")
    n = index(batch_size)
    if n < 1 or x.shape[1] % n or x.shape[0] * x.shape[1] // n < 2:
        raise ValueError("need at least two complete batches without crossing chains")

    # Remove constants shared over draws and alternatives before summation.
    offset = x.max(axis=(0, 1, 2))
    if not np.isfinite(offset).all():
        raise ValueError("each block needs a finite maximum log likelihood")
    terms = (x - offset).sum(axis=-1).reshape(-1, x.shape[2])
    result = summarize(terms)
    density = result.log_z - np.log(len(terms)) + offset.sum()

    # Each column sums to one. A shared draw enters both terms of the contrast.
    mass = np.exp(result.log_weights).reshape(-1, n, x.shape[2]).sum(axis=1)
    b = len(mass)
    mcse = np.sqrt(b / (b - 1)) * np.linalg.norm(mass - mass[:, :1], axis=0)
    return Prediction(density, result.log_z - result.log_z[0], mcse, result.peak)
