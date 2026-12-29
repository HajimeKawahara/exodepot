# Residual modes after a template fit

How many extra patterns should be retained around a fixed spatial
template? For a random vector with covariance $BB^T$, subtract its
ordinary least-squares fit on columns of $A$. In an orthonormal basis
$N$ for the complement, take the singular value decomposition
$N^T B=U S V^T$. The columns of $NU$ are residual modes. The expected
squared error after keeping the first $k$ modes is the sum of the
remaining squared singular values for a centered field.

```python
import numpy as np
from residual_modes import residual_modes

x = np.linspace(0, 1, 12)
templates = np.c_[np.ones_like(x), x]
root = np.linalg.cholesky(np.exp(-abs(x[:, None]-x[None, :])))
modes, variance = residual_modes(templates, root)
np.testing.assert_allclose(templates.T @ modes, 0., atol=1e-12)
print(variance[:3].sum()/variance.sum())
```

Use rows in the same order and units, with equal weights. To describe
a field of signed oscillations on rings, include the ring means and
the fixed oscillation on each ring as templates. For unequal weights,
transform both matrices into weighted coordinates first. Transform modes
back before applying them to the original data.

The columns of the design must be independent. The covariance root
can be rectangular. Singular values below the floating-point scale
of the original root are discarded. Repeated variances define a
subspace whose individual axes can rotate. Retain a complete tied
group when individual directions would be arbitrary.

This is principal component analysis of a projected field. Conditional
Gaussian inference requires additional covariance terms. The variance
ranking says nothing about the detectability of a particular mode.
Evaluate prediction with independent observations before inferring a
useful truncation rank.

Run `python -m pytest -q methods/residual_modes` with NumPy. See the
[numerical record](../../mceg/contracts/residual_modes.yaml).
