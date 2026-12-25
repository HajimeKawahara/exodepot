# Block prediction with uncertainty in the noise or mean

A correlated residual can favor a flexible kernel precisely because of
the feature being scored. Recalculate the weights of a finite grid of
Gaussian models for every held-out block. Include an unknown offset or
other common linear nuisance parameters. Use the predictive density
in the original data units.

From the repository root with NumPy, SciPy, JAX x64 and
[OrthRAMP](https://github.com/HajimeKawahara/orthramp/tree/06f7e35a13b3f20ff9e7bfb72bbff5462ccb55d1)

```python
import numpy as np
from methods.predictive_grid.predict import predictive_grid

y = np.array([1., 2., 2., 4., 3.])
x = np.ones((5, 1))
models = [(np.zeros(5), sd * np.eye(5)) for sd in (1., 3.)]
result = predictive_grid(y, x, models, [[1, 2], [4]], [.5, .5])
print(result.log_scores, np.exp(result.log_training_weights))
```

Each candidate supplies a fixed mean and a lower Cholesky factor in
data order. Use the same full-rank design X and flat coefficient
measure in every case. The training weights have one row per candidate
and one column per block. Individual errors, predictive covariances
and log densities have the same indexing in `predictions`.

For each candidate integrate the linear coefficients using QR of
the whitened X. The volume includes both the covariance determinant
and the determinant of the triangular QR factor. In log space subtract
the [conditional block score](../deleted_blocks) from this full log
integral. Add the log prior and [normalize](../shared_evidence) across
candidates. These are the weights given just the training rows.
Average the conditional densities using those weights.

The nuisance design must remain identifiable after every deletion.
The log integral uses an improper prior and has no absolute evidence
interpretation. Keep data units, design and coefficient normalization
fixed in comparisons. Subtracting large log values may lose precision.
Check extreme cases by direct refitting. Specify the grid and priors
without using the test rows. Refitting a nonlinear mean or selecting
features on all the data invalidates a blind interpretation. Scores
of overlapping deletions are dependent.

Original implementation under the repository MIT license. Test with

```sh
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m pytest -q methods/predictive_grid/test_predict.py
```
