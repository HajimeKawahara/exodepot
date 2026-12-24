# Native spectra conditional on binned depths

What information survives after a fit to the bin means of a spectrum?
For fixed Gaussian noise, turn the remaining information into independent
unit-variance contrasts. Use the same matrix on a model Jacobian to find
sensitivity lost to binning.

```python
import numpy as np
from conditional import Conditional

C = 0.4 ** np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
B = np.array([[0.5, 0.5, 0, 0], [0, 0.25, 0.5, 0.25]])
y, m = np.array([2., 1., 4., -1.]), np.array([1., 0., 3., 2.])
op = Conditional(C, B)
print(op.rank, op.T @ (y-m))                 # two new coordinates
print(op.log_ratio(y, m, np.zeros(4)))      # bins, then extra
print(op.control(y, np.full(4, y.mean())))  # restore B @ y after smoothing
```

Use NumPy and SciPy. Put native pixels on the last axis of `B` and on
both axes of the positive definite covariance `C`. Express spectra in a
common unit such as ppm, and covariance in its square. The observation
of the means must be exactly `u = B @ y`, with noise inherited from `y`.
Overlapping and duplicate rows are allowed. A separate noisy measurement
or an independently reduced spectrum needs another joint noise model.

For selection matrix `S` made from a native boolean `mask`, the gain is
`G = S C Bᵀ (B C Bᵀ)⁺`. The method `mean(m, u)` returns
`S m + G (u − B m)` and `cov` gives the conditional covariance on the
selected rows. Even across a gap, condition on **all** the supplied means.
The operator `T` acts on the full native grid, including pixels needed to
form those means. It satisfies `T C Bᵀ = 0` and `T C Tᵀ = I`. Its rows
can rotate or change sign between decompositions. Compare quadratic forms.

Two SVDs separate the measured and residual subspaces of a covariance
root. The relative rank cutoff applies to singular values of the binned
root and to the largest singular value of the selected root before projection. Inspect both
ranks and vary `rtol` near a degeneracy. Full compression can leave zero
contrasts. This dense calculation is intended for moderate arrays.

With all rows retained, the two fixed-model log likelihood ratios sum to
the native ratio. A mask can discard additional information. Refitting
either model changes the comparison. For a partial set of contrasts and
weighted posterior draws see [contrast updates](../contrast_update).

Adapted from transmission spectroscopy work in
[exojax-examples](https://github.com/HajimeKawahara/exojax-examples).
[MIT license](../../LICENSE). Run from the ExoDepot root.

```sh
python -m pytest -q methods/conditional_spectra/test_conditional.py
```

[Scoped MCEG record](../../mceg/contracts/conditional_spectra.yaml)
