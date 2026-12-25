# Allocate repeat observations across instruments

What is the cheapest entry in a finite observing menu for which a
single linear contrast separates two uncertain spectral families?
A visit in one band can resolve a degeneracy in another. Keep template
identities linked across all instruments.

```python
from methods.repeat_design.allocation import choose

banks = [([[2., 0.]], [[0.]]), ([[0., 2.]], [[0.]])]
plans = [[5, 0], [2, 3], [3, 3]]
result = choose(banks, plans, [5, 5, 6], 2.25)
assert result.status == "optimal" and result.index == 2
print(result.gap)  # sqrt(6)
```

Each pair contains A and B **columns** for one instrument. Whiten
each block by its one-visit noise and project out its own nuisance
directions before calling. Use a common column order across blocks
within each family. Distinct blocks must have independent noise.
Use a row of nonnegative effective counts per menu entry and a cost
in arbitrary common units. Independent repeats give integer counts.
For n repeated visits with identical pairwise correlation rho in
every whitened direction, use n / (1 + (n − 1) rho) for n > 0 and
zero otherwise. This presumes the same mean spectrum in every repeat.

For a fixed direction with unit noise under both hypotheses, a
one-sided Gaussian test of size alpha and power at least p needs
a gap of `norm.isf(alpha) + norm.ppf(p)`. Multiply each whitened
block mean by the square root of its effective count before applying
the corresponding returned weights. The unit norm is joint over
blocks. Calibrate the threshold against the highest B score.

## Search and limitations

Any fixed pair of convex mixtures gives an upper bound on the
achievable gap. Its squared distance is linear in effective counts.
Use this fact to prune all menu rows whenever a new pair is found.
Check the cheapest surviving rows with
[spectral separation](../spectral_separation) after a QR reduction.
A candidate must reach the target on the original stacked templates.

* `optimal` certifies minimum cost among the supplied rows. Ties
  need not give the largest gap.
* `feasible` supplies a qualifying contrast with an unresolved
  cheaper alternative. `lower_cost` bounds the possible saving.
* `infeasible` excludes the whole menu for this linear test.
* `unresolved` means a bound is too close or the search stopped
  after `steps` separation calls. A missing index supplies no test.

The tolerance guards exclusion near the target in noise units.
Use ordinary finite scales and check nearly dependent projections.
The bounds concern a common linear statistic on the supplied families.
They give no guarantee for additional physical spectra, biased
systematics, nonlinear tests or changing noise directions.

Developed for transmission spectra with NumPy and SciPy.
[MIT license](../../LICENSE). From the exodepot root, run

```sh
python -m pytest -q methods/repeat_design/test_allocation.py
```

[Scoped MCEG record](../../mceg/contracts/repeat_design.yaml)
