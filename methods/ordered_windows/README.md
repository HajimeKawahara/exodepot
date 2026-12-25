# How unusual are several residual windows chosen after the fit?

Look for a fixed sequence of nonoverlapping intervals. For an interval I
use the squared distance of its score vector with the covariance of
those same scores, s[I]ᵀ C[I,I]⁻¹ s[I]. Maximize the sum with a dynamic
program. Each candidate can follow the best sequence ending no later
than its start. A prefix maximum avoids enumerating all combinations.

```python
import numpy as np
from methods.ordered_windows.windows import Windows

# Slots are (first allowed index, exclusive upper edge, width).
scan = Windows(np.eye(4), [(0, 4, 2), (0, 4, 1)])
q, where = scan([[0, 3, 4, 2]])
np.testing.assert_allclose(q, [29])
np.testing.assert_array_equal(where, [[1, 3]])
```

Supply one realization per row. Scores can be projected residuals.
For Gaussian block deletion use the fitted score vector in the original
row order and its covariance, the precision after removing linear
nuisance directions. A single window then reproduces the squared
deletion discrepancy in [deleted_blocks](../deleted_blocks).
The sum treats each deletion separately. A joint deletion can differ
because of correlations or shared nuisance parameters.

Calibrate the maximum by applying the identical search to simulated
scores with their **joint** dependence. Allow the same permutations in
every simulation if the order was chosen after inspection. Choosing
widths, fits, or covariance from the data needs its own calibration.
Independent chi-square tails can mislead for overlapping windows.

Use small widths in sample units. Keep gaps outside candidate intervals.
The full score covariance may be singular. Every tested principal
block must be positive definite and well conditioned. Use consistent
units and moderate scales. Cholesky only detects numerical failure.
Run simulations in batches to limit memory.

Original NumPy code under the repository license. Check against direct
enumeration with `python -m pytest -q methods/ordered_windows`.
