"""Sequential, bounded reaction extents for a fixed list of balanced reactions."""
from typing import NamedTuple

import numpy as np


class State(NamedTuple):
    amounts: np.ndarray
    extents: np.ndarray
    mole_fractions: np.ndarray


def advance(amounts, changes, fractions, formula):
    """Consume a fraction of each limiting reagent in reaction order.

    Last axes index species in amounts and reactions in fractions.
    Changes are reaction by species, formula is element by species.
    Amounts are extensive. Use ordinary integer stoichiometry.
    """
    x, s, f, a = [np.asarray(t, dtype=float) for t in (amounts, changes, fractions, formula)]
    if (s.ndim != 2 or 0 in s.shape or a.ndim != 2 or not a.shape[0]
            or x.ndim < 1 or f.ndim < 1 or s.shape != (f.shape[-1], x.shape[-1])
            or a.shape[1] != x.shape[-1]):
        raise ValueError("Inconsistent species, reactions or formula.")
    if not all(np.isfinite(t).all() for t in (x, s, f, a)):
        raise ValueError("Use finite inputs.")
    if (x < 0).any() or (x.max(axis=-1) == 0).any() or (f < 0).any() or (f > 1).any():
        raise ValueError("Use nonnegative amounts with positive total and fractions in [0, 1].")
    if (np.any(a != np.rint(a)) or np.any(s != np.rint(s)) or np.any(a @ s.T)
            or np.any(s.min(axis=1) >= 0) or np.any(s.max(axis=1) <= 0)):
        raise ValueError("Require balanced integer reactions with reactants and products.")
    batch = np.broadcast_shapes(x.shape[:-1], f.shape[:-1])
    x = np.broadcast_to(x, batch + x.shape[-1:]).copy()
    xi = np.empty(batch + f.shape[-1:])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i, row in enumerate(s):
            used = row < 0
            limit = (x[..., used] / -row[used]).min(axis=-1)
            xi[..., i] = f[..., i] * limit
            x += xi[..., i, None] * row
            np.maximum(x, 0., out=x)  # Exhausted reagents may round just below zero.
        return State(x, xi, x / x.sum(axis=-1, keepdims=True))
