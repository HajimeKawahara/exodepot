"""Cubic interpolation on coordinate sections of a multidimensional table."""

from itertools import product
from operator import index

import jax.numpy as jnp
import numpy as np

from methods.corner_grid.grid import _weights


def anchored_weights(knots, anchor, interactions=None):
    """Return integer node coordinates and a function of one query point.

    Use all knots on each axis through the anchor. For each extra section
    give a tuple of sorted axis numbers and a list of knot indices per axis.
    See the README for nesting requirements. Inputs describing the grid
    are static. Queries outside the knot rectangle give NaN weights.
    """
    grids = tuple(np.asarray(k, dtype=float) for k in knots)
    ref = tuple(map(index, anchor))
    if not grids or len(ref) != len(grids):
        raise ValueError("Expected one anchor index per dimension")
    sections = {}
    for i, (x, a) in enumerate(zip(grids, ref)):
        if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not (np.diff(x) > 0).all():
            raise ValueError("Expected finite increasing knots on every axis")
        if not 0 <= a < len(x):
            raise ValueError("Anchor index out of range")
        sections[(i,)] = (tuple(range(len(x))),)
    for axes, subset in (interactions or {}).items():
        dims = tuple(map(index, axes))
        if len(dims) < 2 or tuple(sorted(set(dims))) != dims or len(subset) != len(dims):
            raise ValueError("Specify at least two distinct increasing axes and matching index lists")
        rows = tuple(tuple(map(index, row)) for row in subset)
        for i, row in zip(dims, rows):
            if not 0 <= i < len(grids) or tuple(sorted(set(row))) != row:
                raise ValueError("Invalid axis or unordered knot indices")
            if ref[i] not in row or row[0] != 0 or row[-1] != len(grids[i]) - 1:
                raise ValueError("Each section must include the anchor and span its axes")
        sections[dims] = rows

    nodes = {ref: 0}
    positions = [0]
    sections_used = []
    factors = {}
    for dims, rows in sections.items():
        if len(dims) > 1:
            for k in range(len(dims)):
                face = sections.get(dims[:k] + dims[k + 1 :])
                if face is None or any(
                    not set(r).issubset(f) for r, f in zip(rows[:k] + rows[k + 1 :], face)
                ):
                    raise ValueError("Missing knots on a lower-dimensional section")
        terms = []
        for i, row in zip(dims, rows):
            key = (i, row)
            if key not in factors:
                factors[key] = (_weights(grids[i][list(row)]), jnp.asarray(np.array(row) == ref[i]))
            terms.append(key)
        sections_used.append(terms)
        for ids in product(*rows):
            cell = list(ref)
            for i, j in zip(dims, ids):
                cell[i] = j
            positions.append(nodes.setdefault(tuple(cell), len(nodes)))
    ids = jnp.asarray(positions)

    def weights(point):
        p = jnp.asarray(point)
        if p.shape != (len(ref),):
            raise ValueError("Expected one coordinate per dimension")
        delta = {key: fn(p[key[0]]) - at_anchor for key, (fn, at_anchor) in factors.items()}
        values = [jnp.ones(1)]
        for terms in sections_used:
            w = delta[terms[0]]
            for k in terms[1:]:
                w = jnp.outer(w, delta[k]).ravel()
            values.append(w)
        out = jnp.zeros(len(nodes)).at[ids].add(jnp.concatenate(values))
        return jnp.where(jnp.isfinite(out).all(), out, jnp.nan)

    return np.array(list(nodes)), weights
