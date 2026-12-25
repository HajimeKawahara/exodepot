# Predict many channels on the same sparse sample

Use ordinary kriging when the responses have different unknown constant
means but share an input covariance up to scale. Build one projection
for the table. Reuse it for predictions, derivatives in the query and
leave-one-out checks across all output channels.

```python
import jax
import numpy as np
from methods.ordinary_kriging.weights import ordinary

x = np.array([0., 1., 2.])
table = np.column_stack([x**2, 3. + x])
with jax.enable_x64():
    op = ordinary(np.linalg.cholesky(np.eye(3)))
    # No covariance with the query, so the prediction is the sample mean.
    np.testing.assert_allclose(op.weights(np.zeros(3)) @ table, [5./3., 4.])
    np.testing.assert_allclose((op.leave_one_out() @ table)[1], [2., 4.])
```

Pass the lower Cholesky factor of the training covariance including
measurement error or regularization. Cross covariance with the query
uses the same units and row order. Exclude independent training noise
from that cross covariance. The resulting weights are dimensionless and
can be negative. For repeated large spectra, center the table before
multiplying and restore the common reference spectrum afterwards.

For covariance K, put c = K⁻¹ 1 and b = c / (1ᵀc). OrthRAMP removes
the constant after whitening. Its projected precision is
P = K⁻¹ − c bᵀ. A cross covariance row k gives weights bᵀ + kP.
The diagonal deletion identity in [deleted_blocks](../deleted_blocks/)
gives all singleton predictions at fixed K. Refitting the kernel after
omitting a row requires a new projection. Use independent checks when
selecting kernels on the same data.

This dense calculation requires well-conditioned real factors and x64.
Check conditioning before relying on cancellation in the weights.
For larger tables consider local predictions. Original MIT implementation
using JAX and [OrthRAMP](https://github.com/HajimeKawahara/orthramp).
Run the augmented-system and subset refits from the repository root.

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m pytest -q methods/ordinary_kriging
```
