# Bivariate Gaussian mass in a finite rectangle

Use this correction to integrate two bounded nuisance coefficients after
completing a Gaussian square. Add the log probability to the unrestricted
log integral. Include any prior normalization separately. All means share
the same covariance and bounds, in coordinate order. A change of variable
such as variance to width can change the prior.

```python
from rectangle import log_mass
import numpy as np

p = log_mass([[0, 0], [1, 1]], np.eye(2), [-1, -1], [1, 1])
np.testing.assert_allclose(np.exp(p[0]), 0.682689492137**2)
assert p[1] < p[0]
```

The code integrates one marginal with fixed Gauss–Legendre nodes.
It evaluates the conditional interval in log space. To avoid subtracting
nearly equal CDFs, it uses four nodes to integrate the density directly
when the standardized width w and lower endpoint z satisfy w (1 + |z|) ≤ 0.1.
This keeps the log density variation below 0.1 across the interval.
[Uniform amplitude integration](../uniform_amplitude/) uses a similar rule.

Choose `axis` for the narrower interval in marginal standard deviations. Compare
orders, and both axes when feasible. A very wide domain, nearly singular
correlation or an extreme tail can leave a peak unresolved without a warning.
The bounds must remain distinct in floating point. The calculation
has no rigorous error bound. Split difficult boxes or use adaptive quadrature.

Original implementation using NumPy and SciPy under the repository license.
Run `python -m pytest -q test_rectangle.py` in this directory to check
independent tails, the Gaussian quadrant identity, and adaptive integration.
