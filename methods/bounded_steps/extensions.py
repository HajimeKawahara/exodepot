"""Compare local model extensions when fitted parameters can reach a bound."""

import jax
import numpy as np
from orthramp import evaluate_amplitude, orthramp
from scipy.optimize import lsq_linear


def rank_steps(residual, jacobian, responses, lower, upper, limit=1.):
    """Compare one nonnegative response at a time on a shared whitened grid.

    Bounds on the nuisance step must contain zero. Each candidate amplitude
    ranges from zero to its limit. Return gains relative to a refitted null,
    plus the OrthRAMP prediction with the nuisance bounds relaxed.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Enable JAX float64.")
    args = residual, jacobian, responses, lower, upper, limit
    if any(np.iscomplexobj(a) or not np.all(np.isfinite(a)) for a in args):
        raise ValueError("Inputs must be finite and real.")
    r, J, G, lo, hi, cap = (np.asarray(a, float) for a in args)
    if (J.ndim != 2 or G.ndim != 2 or not J.size or not G.size or
            r.shape != J.shape[:1] or r.size != G.shape[0]):
        raise ValueError("Expected a vector and two designs with matching rows.")
    lo, hi = (np.broadcast_to(a, J.shape[1:]) for a in (lo, hi))
    cap = np.broadcast_to(cap, G.shape[1:])
    if np.any((lo > 0) | (hi < 0) | (lo >= hi)) or np.any(cap <= 0):
        raise ValueError("Use intervals of positive width containing zero.")

    def fit(X, l, h):
        x = lsq_linear(X, r, bounds=(l, h), method="bvls", tol=1.e-12).x.clip(l, h)
        e = r - X @ x
        g = X.T @ e
        gap = 2. * np.maximum(g * (h - x), g * (l - x)).sum()
        if not np.isfinite(gap) or gap > 1.e-10 * max(1., r @ r):
            raise ArithmeticError("Unresolved box fit. Check column scales.")
        return x, e @ e, gap

    base, loss, err = fit(J, lo, hi)
    stats = orthramp(r, J, G, np.ones_like(r))
    free = evaluate_amplitude(stats["score"], stats["q"], lower=0., upper=cap)
    fits = [fit(np.column_stack((J, z)), np.r_[lo, 0.], np.r_[hi, h])
            for z, h in zip(G.T, cap)]
    steps, costs, gaps = map(np.asarray, zip(*fits))
    return dict(null=base, steps=steps, gain=loss-costs, error=err+gaps,
                projected=np.asarray(free["gain_bounded"]), q=np.asarray(stats["q"]))
