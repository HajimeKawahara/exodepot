# Posterior probability bounds under log weight errors

How much can a predictive probability change if each log likelihood
has a known absolute error bound? Give `probability_bounds` the
conditional probabilities on a fixed grid or chain, the nominal log
weights in natural units, and a scalar or vector of error bounds.
Use zero log weights for equally weighted draws. A value of minus
infinity excludes a draw.

```python
import numpy as np
from methods.posterior_bounds.weights import probability_bounds

bounds = probability_bounds([.2, .8], [0, 0], np.log(2))
np.testing.assert_allclose(bounds, [.32, .68])
```

The derivative of the normalized mean with respect to a log weight
has the sign of that component's probability minus the mean. At a
minimum, increase the weights below the mean and decrease those
above it. Reverse the choices for a maximum. Sorting the probabilities
and bisecting the split gives both extremes in O(n log n) time and
O(n) space. To bound uncertain probabilities as well, evaluate the
lower endpoint vector for the minimum and the upper for the maximum.

The box permits independent perturbations, which can overstate sensitivity
to correlated errors. Results depend on the assumed bounds and cannot
cover missing posterior support or sampling error. Double precision can
round a very small tail to zero. Compute the desired tail directly.

Original NumPy implementation under the repository license.
Run `python -m pytest -q methods/posterior_bounds` from the root
to compare with all vertices for small synthetic examples.
