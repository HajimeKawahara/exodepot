# Is a central dip required when neither peak position is known?

For ordered samples y, define the valley depth as the largest positive
drop of one sample below **both** flanks, maximizing over triples of
ordered indices. A unimodal sequence has depth zero.

```python
import numpy as np
from valley import bracket

lo, hi, z, per_pivot = bracket([1., 0., 1.], .1*np.eye(3))
assert .85 < lo <= hi+1e-10 < .86
```

The family is y + A z with Euclidean norm of z at most one. For example,
A can already include the coefficient covariance square root, prediction
matrix and an error radius. Inference of that radius is external.

Fix a putative peak index m. Bound decreases on the left of m and
increases on the right, including m on both sides. The larger bound
dominates every triple. Choosing a global maximum for m gives equality.
The problem for each pivot is convex. The implementation adds violated
pairs and solves a small epigraph problem. A nonnegative weighted sum
of differences with mass at most one is a lower bound. Its minimum over
the ball is the weighted center difference minus the norm of the weighted
response difference. Each pivot needs its own lower bound. A profile
evaluated at a feasible z gives the upper bound.

To enforce further linear constraints pass `limits=(H, h)` with H z ≤ h.
Supply an interior `start` in the unit ball if zero is infeasible or on a
boundary. In a lower bound one can add any nonnegative combination of
H z − h before minimizing over the ball. The upper bound uses a segment
back to the interior point if an iterate crosses a constraint.

Inspect the returned gap. Early termination can weaken the bounds.
They use floating-point arithmetic and apply to the supplied sample grid.
A continuous curve can have additional or deeper dips between samples.
This test leaves the continuum sign free and imposes no emission physics.

Original implementation under the repository license. Requires NumPy
and a SciPy SLSQP implementation exposing multipliers. Run
`python -m pytest -q test_valley.py` to check analytic three-point cases
and exact one-dimensional breakpoint searches.
