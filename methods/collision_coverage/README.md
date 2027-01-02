# Missing collision rates in statistical equilibrium

Which requested level pairs have a tabulated rate at this temperature?
Audit one collider and one source at a time, before interpolation,
estimates and detailed balance. A table can report zero. A positive
fallback can hide an absent row. Numerical rates alone cannot tell
these cases apart.

```python
import numpy as np
from methods.collision_coverage.pairs import coverage

want = np.triu(np.ones((3, 3), bool), 1)
result = coverage(want, [[0, 1], [0, 2]], [[100, 500], [200, 400]], 500)
assert result.covered[0, 1] and result.outside[0, 2] and result.missing[1, 2]
```

Use the strict upper triangle of a boolean mask to choose the pairs.
Supply one zero-based pair `i < j` per table row, even for downward
coefficients, and one inclusive temperature interval in K per row.
The three masks partition the request for each input temperature.
Each has the temperature axes followed by the two level axes.

For a radiative subset use `np.triu(A.T > 0, 1)` when spontaneous rates
run from row to column in energy order. Keep estimates and [LS splits](../term_collision_rates/)
in separate masks. Check the mapping and any overlap before replacing
both directions of a pair. A listed interval assumes usable samples
throughout. This test cannot establish accuracy, connectivity or the
importance of an omitted process.

Original NumPy implementation under the repository MIT license.
Run `python -m pytest -q methods/collision_coverage` from the root.

[O I electron collision audit](uses/oxygen.md) ·
[Scoped MCEG record](../../mceg/contracts/collision_coverage.yaml)
