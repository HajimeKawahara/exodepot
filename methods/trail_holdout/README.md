# Hide a moving trail in a two-way spectral fit

How well do the other pixels predict a line that moves during transit?
Use a Boolean mask before fitting the stellar spectrum and continuum.
On whitened rectangular arrays, fit

    Y = left @ A + B @ right.T + noise

where A and B are unrestricted. Whiten the bases and data consistently.
For example, independent errors with separable inverse scales permit
scaling rows of left by time weights, rows of right by spectral weights
and Y on both axes. Known missing rows or columns can first be dropped.

```python
import numpy as np
from trail import holdout

rng = np.random.default_rng(2026)
cube = rng.normal(size=(2, 12, 40))
gap = np.abs(np.arange(40) - 2 * np.arange(12)[:, None]) < 2
error, gram, logdet = holdout(cube, np.ones((12, 1)), np.ones((40, 1)), gap)
a = np.array([1., -.5])  # data minus half a fixed template
score = .5 * (logdet - gap.sum() * np.log(2*np.pi) - a @ gram @ a)
```

The prediction integrates all estimable trend coefficients under a flat
prior and unit Gaussian noise. For each channel, error contains the data
minus the training fit everywhere. Gram uses only the gap with its full
conditional precision. For scores in input units add the held log
whitening Jacobian. No uncertainty in whitening or mask choice is included.

Eliminate each pixel's time coefficients first. Constrain the remaining
time dependence to the orthogonal complement of left to remove the
overlap. The full design in these coordinates is orthonormal. Thus the
held precision equals the held block of the complete residual projector.
The held errors dotted with the complete residuals give Gram. The
determinant lemma gives the log precision determinant from the retained
trend normal matrix. The remaining dense system has dimension
`rank(right) * (times - rank(left))`. Prefer the smaller orientation.

Check both design ranks. The tolerance applies to reduced normal
eigenvalues. An unobserved row, column or disconnected blocks can
make the prediction unidentified. For general correlated inputs see
[deleted_blocks](../deleted_blocks). This implementation avoids the
full time-by-wavelength covariance and keeps channel cross terms.

Developed for exojax-escape, MIT license. Run with NumPy, SciPy and pytest.

```sh
python -m pytest -q methods/trail_holdout/test_trail.py
```

[Scoped evidence](../../mceg/contracts/trail_holdout.yaml)
