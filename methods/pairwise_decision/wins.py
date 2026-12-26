"""Conservative decisions for a complete set of pairwise Gaussian scores."""
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr, ndtri


class Rule(NamedTuple):
    first: np.ndarray
    second: np.ndarray
    power: np.ndarray
    error: np.ndarray

    def decide(self, scores):
        """Return the class beating every other class, or -1 if undecided."""
        x = np.asarray(scores, float)
        if x.shape != self.first.shape or not np.isfinite(x).all():
            raise ValueError("expected one finite score per pair")
        i, j = np.triu_indices(len(self.power), 1)
        wins = np.bincount(i[x > self.first], minlength=len(self.power))
        wins += np.bincount(j[x < self.second], minlength=len(self.power))
        index = np.flatnonzero(wins == len(self.power) - 1)
        return int(index[0]) if index.size else -1


def calibrate(n, first_min, second_max, sd, *, size=.01):
    """Use pairs (i, j), i < j, in lexicographic order.

    For each pair the expected score must be at least first_min under
    class i and at most second_max under class j. Supply Gaussian marginal
    standard deviations for the actual experiment. Dependence is arbitrary.
    """
    if not isinstance(n, int) or n < 2 or not 0 < size < .5:
        raise ValueError("expected at least two classes and size between zero and .5")
    shape = (n*(n-1)//2,)
    a, b, s = [np.broadcast_to(np.asarray(x, float), shape) for x in (first_min, second_max, sd)]
    if (not np.isfinite([a,b,s]).all() or
            (s <= 0).any() or (a <= b).any()):
        raise ValueError("expected finite separated means and positive noise for every pair")
    z = -ndtri(size / (n - 1))
    mid = .5*a + .5*b
    first = np.maximum(mid, b + z*s)
    second = np.minimum(mid, a - z*s)
    if not np.isfinite([first,second]).all():
        raise ValueError("rescale the scores")
    i, j = np.triu_indices(n, 1)

    def totals(left, right):
        return np.bincount(i, left, n) + np.bincount(j, right, n)

    miss = totals(ndtr((first-a)/s), ndtr((b-second)/s))
    error = totals(ndtr((second-a)/s), ndtr((b-first)/s))
    if error.max() > size*(1 + 1.e-10):
        raise FloatingPointError("center and rescale the scores")
    return Rule(first, second, np.maximum(0., 1.-miss), error)
