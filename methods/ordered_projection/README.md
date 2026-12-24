# Project a spectrum onto a velocity order

Fit a bounded nonnegative line profile to samples by weighted least
squares. Allow independent heights wherever the unknown line centers can
reverse the distance ordering. This method can provide feasible spectra
during an inverse problem. Use [ordered_profiles](../ordered_profiles/)
for a signed linear objective.
Projecting detector weights also gives a bound on
[saturated absorption](../ordered_absorption/) for many depth budgets.

```python
from methods.ordered_projection.projection import ordered_projection

fit, error = ordered_projection([1, 0, 2, 0, 1], radius=1, peak=2)
assert error < 1e-6
fit, error = ordered_projection([1, 0, 2, 0, 1], 1, 2, weights=[.5, 2, 1, .5, 2])
assert abs(fit[0] - .2) < 1e-8 and abs(fit[-1] - .8) < 1e-8
```

Use one real vector on a symmetric odd grid. Express the radius of the
allowed centers in grid spacings, rounded up. A point closer than another
to both endpoints must be at least as bright. Equal distances count. The
output obeys this order and the interval [0, peak]. The objective is
Σ wᵢ(xᵢ − zᵢ)² with positive weights, one per sample or a common scalar
(default 1). For independent noise use inverse variances. In the example
the two outer pairs pool to 0.5 with equal weights. Increasing the weight
on the second and fifth samples pulls the pairs toward 0 and 1 respectively.

For a single central velocity, pool mirror pairs by weight before weighted
isotonic regression. Otherwise use Dykstra's algorithm on three sets.
The two outer tails increase toward the center. Each outer point also
forces its reflection across the nearer endpoint up to at least its own
height. A violated pair moves to its weighted mean. Pairs for a given
endpoint are disjoint. These conditions imply
all ordered pairs by transitivity. A final running maximum raises any
remaining low points to give a feasible upper envelope.

For input x, feasible output z and true projection p, the projection
inequality gives Σ wᵢ(pᵢ − zᵢ)² ≤ Σ wᵢ(xᵢ − zᵢ)(pᵢ − zᵢ). The support oracle
maximizes the right side over admissible profiles in place of p. Clipping
an optimum to the largest absolute sample preserves optimality. The
returned error bounds the distance in the same weighted norm. Multiplying
all weights by four doubles this bound and leaves the fit unchanged. Increase sweeps
if the estimate remains large. Roundoff can dominate a very small gap.
Check scaling, especially at extreme dynamic range. The solver assumes
a diagonal metric. The ordered shapes relax a physical emission model.

Original NumPy and SciPy implementation. Compare to dense constrained
quadratic fits on small grids from the repository root.

```sh
python -m pytest -q methods/ordered_projection/test_projection.py
```

[Scoped MCEG record](../../mceg/contracts/ordered_projection.yaml)
