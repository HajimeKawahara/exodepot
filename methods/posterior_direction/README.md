# Leave a direction out of a Gaussian posterior

Does the rest of a spectrum predict a line contrast? Keep the nonlinear fit
and delete one linear measurement. Each posterior draw can have its own
mean and noise covariance. A finite grid with full-data posterior weights
works too. Fix the unit vector before examining the spectrum for a
calibrated check.

```python
import numpy as np
from methods.posterior_direction.direction import delete_direction

# Two posterior components. Each precision can be applied by a solve.
y = np.array([0.5, -0.2])
u = np.array([0.6, 0.8])
m = np.array([[0.1, 0.0], [0.2, -0.1]])
P = np.array([np.eye(2), np.diag([1., 2.])])
result = delete_direction(np.sum((P @ u) * (y - m), axis=1), (P @ u) @ u)
print(result.error, np.exp(result.log_two_sided), result.ess)
```

For precision P and mean m pass b = uᵀP(y − m) and a = uᵀPu. The
conditional error on uᵀy given its orthogonal complement is b/a, with
variance 1/a. Divide the full posterior weights by this conditional
Gaussian density and normalize with [shared_evidence](../shared_evidence).
The result includes the predictive error (observation minus mean),
log density, natural log of twice the smaller mixture tail, deleted log
weights, inverse sum of squared weights and largest weight. Use one
consistent coordinate system. A direction in whitened coordinates
corresponds to a different measurement in the original units.

The identity is exact on a grid with full support. On posterior samples
inverse likelihood weights can miss important regions. Inspect concentration
and independent chains, and refit on the complementary data when needed.
The effective weight count ignores autocorrelation. Adaptive choice of
direction changes the interpretation of a tail. Include all latent
parameters or integrate them into the component likelihoods consistently.

For a flat linear fit see [deleted_blocks](../deleted_blocks). Run
`python -m pytest -q methods/posterior_direction` from the repository
root for a direct comparison to lower-dimensional fits. Original code
under the repository MIT license.
