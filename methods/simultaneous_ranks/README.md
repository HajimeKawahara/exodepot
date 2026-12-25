# Simultaneous rank check for different residual diagnostics

Does a spectrum pass a set of tests with very different scales and strong
dependence? For example, compare a total squared residual, the peak across
many trial line patterns and a minimum flux in adjacent pixels. Simulate
all three on each realization, including the search for a peak.

```python
from methods.simultaneous_ranks.ranks import simultaneous

table = [[4, 1, 8], [2, 4, 5], [2, 0, 8], [0, 3, 9], [1, 9, 3]]
result = simultaneous(table, ["upper", "lower", "two"])
assert result.global_p == 0.4
```

Put the measurement first. Each other row is one joint simulation under
the complete null. All rows must be exchangeable. For every column count
values at least as extreme, including the row itself and all ties. For
two-sided statistics rank by the smaller of the two inclusive counts,
again counting ties. Doubling that smaller count can assign a different
probability for discrete scores.

The minimum rank in each row scores the most exceptional diagnostic.
For each observed marginal rank, count row minima at least as extreme
to obtain the adjusted tail fraction. Its minimum is the global p-value.
This construction is permutation equivariant. With exchangeable rows
the observed minimum has a uniformly selected position in the sorted
row minima, with ties resolved conservatively. Duplicated columns give
no penalty. The adjustment concerns the complete null only.

This is a small independent NumPy and SciPy implementation inspired by
[rank envelopes](https://arxiv.org/abs/1506.01646). Use it only with
a fixed procedure applied equally to observation and replicates. Fitting
only the observation, selecting diagnostics after inspection, ignoring
shared noise or resampling columns independently can all invalidate a
test. The smallest reportable tail is one divided by the total row count.

Run `python -m pytest -q methods/simultaneous_ranks/test_ranks.py`.
The tests include all binary 3 by 2 tables, with each row taken as
the observation, under two choices of tails.
