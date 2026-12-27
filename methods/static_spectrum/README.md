# A shared spectral discrepancy across exposures

For data on the same wavelength grid with exposure weights w, marginalize
an additive random spectrum with covariance H and independent exposure
errors with common covariance E. In exposure-major order the covariance is
I ⊗ E + wwᵀ ⊗ H. A single temporal direction parallel to w has wavelength
covariance E + (wᵀw) H. Its orthogonal complement has covariance E.

```python
import numpy as np
from shared import SharedSpectrum

op = SharedSpectrum([1., .9, 1.1], np.eye(5) * .25)
r = np.ones((3, 5))
chi2 = np.sum(r * op.apply(r))
whitened = op.apply(r, whiten=True)
np.testing.assert_allclose(chi2, np.sum(whitened**2))
log_density = -.5 * (chi2 + op.logdet + r.size * np.log(2*np.pi))
```

Pass a symmetric positive semidefinite H and positive definite E in squared
data units. E defaults to identity. Ensure positive semidefiniteness of H
at the source. Use the same whitening on residuals and response columns.
Masks must agree across exposures. For a wavelength subset, restrict both
covariances before building the operator. The log determinant matters when
comparing different error models. Exposure-dependent wavelength grids,
time-variable discrepancy patterns and nonseparable noise need other models.

Original NumPy and SciPy implementation under the repository MIT license.
Dense wavelength matrices suit moderate spectra. Run
`python -m pytest -q methods/static_spectrum` for a comparison against
the full Kronecker covariance, including correlated per-exposure noise.
