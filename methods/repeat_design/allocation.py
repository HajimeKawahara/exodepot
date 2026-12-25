"""Choose a low-cost repeat program for one robust linear contrast."""
from dataclasses import dataclass

import numpy as np

from methods.spectral_separation.separation import separate


@dataclass(frozen=True)
class Choice:
    status: str
    index: int | None
    gap: float
    lower_cost: float
    evaluations: int
    weights: tuple | None


def choose(blocks, counts, cost, required, *, tol=1e-7, steps=200):
    """Search a finite menu. Each input block is a pair of whitened template banks."""
    counts, cost = np.asarray(counts, float), np.asarray(cost, float)
    if (counts.ndim != 2 or not counts.size or counts.shape[1] != len(blocks)
            or not np.isfinite(counts).all() or np.min(counts) < 0
            or cost.shape != (len(counts),) or not np.isfinite(cost).all()
            or cost.min() < 0 or not 0 < required < np.inf or not 0 < tol < required
            or not isinstance(steps, int) or steps < 1):
        raise ValueError("invalid effective counts, costs, gap or search limits")
    pairs = []
    for a, b in blocks:
        a, b = np.asarray(a, float), np.asarray(b, float)
        if (a.ndim != 2 or b.ndim != 2 or not a.size or not b.size or len(a) != len(b)
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("expected finite channel by template matrices")
        size = (a.shape[1], b.shape[1])
        if pairs and size != widths:
            raise ValueError("template counts must match across blocks")
        widths = size
        pairs.append((a - b[:, :1], b - b[:, :1]))

    # One feasible pair of convex mixtures bounds every program from above.
    # Start with the first pair of actual templates.
    def bound(left, right):
        d = np.array([np.linalg.norm(a @ left - b @ right) for a, b in pairs])
        return np.sqrt(counts @ (d * d))

    upper = bound(*(np.eye(1, k)[0] for k in widths))
    undecided = np.inf
    calls = 0
    order = np.lexsort((-upper, cost))
    for i in order:
        if upper[i] < required - tol:
            continue
        if calls == steps:
            return Choice("unresolved", None, 0., min(undecided, cost[i]), calls, None)
        calls += 1
        x = np.vstack([np.sqrt(n) * np.column_stack(pair)
                       for n, pair in zip(counts[i], pairs)])
        q, r = np.linalg.qr(x, mode="reduced")
        fit = separate(*np.split(r, [widths[0]], axis=1), np.eye(len(r)), tol=tol)
        if fit.weights is not None:
            w = q @ fit.weights
            score = w @ x
            gap = (score[:widths[0]].min() - score[widths[0]:].max()) / np.linalg.norm(w)
            if gap >= required:
                edges = np.cumsum([len(a) for a, _ in pairs])[:-1]
                weights = tuple(np.split(w / np.linalg.norm(w), edges))
                status = "optimal" if cost[i] <= undecided else "feasible"
                return Choice(status, int(i), float(gap), min(undecided, cost[i]), calls, weights)
        upper = np.minimum(upper, bound(fit.mixture_a, fit.mixture_b))
        if upper[i] >= required - tol:
            undecided = min(undecided, cost[i])
    status = "infeasible" if np.isinf(undecided) else "unresolved"
    return Choice(status, None, 0., undecided, calls, None)
