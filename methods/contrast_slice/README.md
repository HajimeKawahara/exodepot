# Fix a linear contrast while preserving a Gaussian field penalty

Does a fit need a dip between two neighboring regions? Set that one
contrast to zero and refit all remaining directions. Use a field
`q = F @ z` with quadratic penalty `z @ z`. A rectangular root `F` can
encode a zero mean or a restricted field. If the fit already uses an
orthonormal basis `V` for the allowed white coordinates, pass it as
`span`. This permits the same check at several truncation ranks.

```python
import numpy as np
from contrast_slice import contrast_slice

points = np.arange(5)
F = np.linalg.cholesky(0.7 ** abs(points[:, None] - points))
c = np.array([0., 0.5, -1., 0.5, 0.])
z0, U = contrast_slice(F, c)
x = np.arange(U.shape[1]) / 10
q = F @ (z0 + U @ x)
np.testing.assert_allclose(c @ q, 0., atol=1e-14)
```

In allowed coordinates the constraint is the row `b = c @ F @ V`.
The minimum penalty offset for target `value` is parallel to `b`.
Map that offset and an orthonormal basis for its perpendicular space
back through `V`. The penalty becomes `z0 @ z0 + x @ x`. Include the
constant when comparing fits at different targets. Subtract the
contrast of any fixed mean from the target before calling.

The routine rejects an unresolved contrast, including one that already
vanishes on the supplied space. Check units, row order and numerical
rank. For a truncated fit, condition within the chosen span. The
[residual variance ranking](../residual_modes) alone does not define
that conditional covariance. A constrained minimum gives a profile
comparison. Posterior odds require separate inference.

Adapted from [DORAEX](https://github.com/HajimeKawahara/doraex) under
the [MIT license](../../LICENSE). Use NumPy and SciPy. Run
`python -m pytest -q methods/contrast_slice` from the exodepot root
for the [conditional moment checks](../../mceg/contracts/contrast_slice.yaml).
