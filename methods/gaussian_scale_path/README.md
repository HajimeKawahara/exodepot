# A Gaussian prior scale grid from a Gram matrix

Vary the strength of correlated noise or the prior width of nuisance
coefficients without retaining the full observation matrix. Whiten data
and templates together. Put quantities to retain in columns A, then the
nuisance modes in B. For each standard deviation s, the function returns
Aᵀ C⁻¹ A and log det C, where C = I + s² B Bᵀ. The covariance term matters
when comparing scales. For a nontrivial prior shape, first apply its
square root to the mode columns. Independent blocks can be integrated
successively with their log determinants added.

```python
import numpy as np
from scale_path import scale_path

x = np.array([[1., 1.], [2., 1.]])
g, d = scale_path(x.T @ x, 1, [0., 1.])
np.testing.assert_allclose(g[:, 0, 0], [5., 2.])
np.testing.assert_allclose(d, [0., np.log(3.)])
```

For a residual in the first column the log density up to a shared
constant is −(g[:, 0, 0] + d)/2. Use identical rows and whitening, or
include the missing likelihood terms. The routine assumes a proper
zero-mean Gaussian prior. Choose a scale grid and prior weights separately.
Large scales, strongly unequal column norms or near cancellation can lose
precision. Compare against a direct QR or covariance solve in such cases.
Small negative eigenvalues within roundoff are tolerated.

Original NumPy implementation of the Woodbury identity and matrix
determinant lemma under the repository license. Run
`python -m pytest -q test_scale_path.py` in this directory.
