# When does a residual covariance give a prediction precision?

Consider three times and three pixels with independent unit noise.
Fit a free mean per time and per pixel. A line moves one pixel per
exposure. Give each diagonal entry its own bin of unit weight.

The complete residual projector is the Kronecker product of two
mean-subtraction matrices. Its diagonal-pixel block P therefore has
4/9 on the diagonal and 1/9 elsewhere. This is the covariance of
the three residuals after fitting **all** pixels. When fitting only
the other six, the [prediction errors](../../deleted_blocks/) have
covariance P⁻¹. The [moving trail solver](../../trail_holdout/) uses
P for its quadratic form.

```python
import numpy as np
from methods.projected_bins.propagate import covariance
from methods.trail_holdout.trail import holdout
from methods.deleted_blocks.deletion import deleted_blocks

y = np.eye(3)
held = y.astype(bool)
labels = np.full(y.shape, -1)
labels[held] = np.arange(3)
u = np.ones((3, 1)) / np.sqrt(3)
p = covariance(labels, 1., u, u, 3)
np.testing.assert_allclose(p, np.eye(3)/3 + 1/9, atol=1e-14, rtol=0)

design = np.c_[np.kron(u, np.eye(3)), np.kron(np.eye(3), u)]
fit, = deleted_blocks(y.ravel(), design, np.eye(9), [[0, 4, 8]])
error, gram, logdet = holdout(y[None], u, u, held)
np.testing.assert_allclose(fit.covariance @ p, np.eye(3), atol=1e-14, rtol=0)
np.testing.assert_allclose(error[0, held], fit.error, atol=1e-14, rtol=0)
np.testing.assert_allclose([p.sum(), fit.covariance.sum()], [2, 4.5], rtol=1e-14)
np.testing.assert_allclose([gram[0, 0], fit.chi2, logdet], [2, 2, np.log(2/27)],
                           atol=1e-14, rtol=0)
```

The variance of the sum is 2 for fitted residuals and 4.5 for prediction
errors. Invert before combining pixels. With only two times and two
pixels the block has a null direction and both prediction routines
reject the deletion.

Run from the root at [d223d65](https://github.com/HajimeKawahara/exodepot/tree/d223d65045dfaa3f39aa5f35bd44ab045ba8e1d2)
with [OrthRAMP](https://github.com/HajimeKawahara/orthramp/tree/881c0fdad280c11c84b3cd3930c51e991e7eb3e7)
and `JAX_ENABLE_X64=true`. Checked on CPU with JAX 0.10.0, NumPy 2.1.0
and SciPy 1.17.1. The identity assumes fixed nuisance spaces and mask.
