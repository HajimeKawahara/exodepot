# Leave a block out of a correlated Gaussian fit

Can the remaining wavelengths predict a suspicious spectral feature?
For each block, compute the observed minus predicted vector, full
prediction error covariance, squared Mahalanobis distance and normalized
joint log density. Use one OrthRAMP projection across candidate blocks.
The algorithm works for time samples or instruments as well.

```python
import numpy as np
from deletion import deleted_blocks

y = np.arange(6.)
fit, = deleted_blocks(y, np.ones((6, 1)), np.eye(6), [[2, 3]])
np.testing.assert_allclose(fit.error, [-.5, .5])
np.testing.assert_allclose(fit.covariance, np.eye(2) + .25)
```

Use a fixed mean, fixed positive definite covariance and a fixed linear
design with unconstrained coefficients. Pass residuals relative to the
mean in the original units and a lower Cholesky factor in the same units.
Supply one design row per observation and zero-based integer indices in
the desired output order. The error has the input units. Covariance
has squared units. Compare log densities only for the same data and units.
Append independent Gaussian constraints as additional training rows.

If A whitens and projects off the design, put P = AᵀA. For block I, the
prediction error is the solution of P[ I,I ] e = (P y)[ I ], and its
covariance is the inverse of P[ I,I ]. This is the universal kriging
deletion identity in [Ginsbourger and Schärer](https://arxiv.org/abs/2101.03108).
OrthRAMP forms A on selected columns of the identity. Memory grows with
the product of input size and number of distinct deleted rows. Batch
disjoint requests if necessary.

The routine rejects deletions that lose a required direction relative
to the known-mean precision. Check row selection and nuisance support
before changing the tolerance. Nonlinear tangent fits are local estimates.
Re-estimating covariance or choosing features on the same data can bias
scores. Overlapping blocks have dependent errors even for white noise
after fitting. Selection requires calibration. This calculation cannot
turn a previously inspected feature into a blind test.

Run the independent complement fits with NumPy, SciPy, JAX, pytest and
[OrthRAMP](https://github.com/HajimeKawahara/orthramp/tree/06f7e35a13b3f20ff9e7bfb72bbff5462ccb55d1).

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m pytest -q methods/deleted_blocks/test_deletion.py
```

Original implementation under the repository MIT license.
