# Bound one fit score while retaining another

Given a floor on a first score, bound the best attainable second score.
Use fits on a common convex domain. Both scores must be concave in the
same parameters. Examples include reductions in squared error for two
linear measurements of a shared nonnegative mixture.

```python
from frontier import tradeoff

r = tradeoff([[0, 3], [4, 1]], [[1, 0], [1, 2]], [4, 6], 1.)
assert r.lower == r.upper == 2.5
```

Each row of `scores` comes from a feasible point. Each nonnegative row
(a, b) of `weights` and its entry u in `ceilings` must satisfy aG₁ + bG₂ ≤ u
throughout the domain. Supply verified upper limits, for example from
[conic mixture fits](../conic_mixture/). A fitted value alone cannot
establish such a limit. The two lists can have different lengths.

For G₁ ≥ f, each b > 0 gives the upper limit (u − af) / b. The first
score alone can rule out feasibility. For the lower bound, intersect
the simplex of mixtures of the supplied points with the floor on the
weighted average of G₁. Its vertices use one point or interpolate along
an edge. Mixing the parameters with the returned coefficients attains
at least both averaged scores by concavity. These are numerical bounds.
Rescale poor units and check the actual mixture when near a boundary.

An absent mixture gives a lower bound of −∞. An upper bound of −∞
indicates an excluded floor, +∞ indicates a missing upper limit.
The gap can be large. Add weights near the limiting row and refit.
Changing the domain between fits or using a nonconvex parameterization
can invalidate these conclusions.

Run `python -m pytest -q methods/score_tradeoff/test_frontier.py`
with NumPy, SciPy and pytest. The [record](../../mceg/contracts/score_tradeoff.yaml)
covers synthetic inputs.
