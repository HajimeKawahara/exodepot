# Linear contrasts under unequal limits on nuisance groups

Estimate a contrast in whitened data with known noise scale. Each group of
possible contaminants has its own Euclidean amplitude limit. This conic
variant of [bounded_bias](../bounded_bias) uses residual coordinates and
works with a rank deficient nuisance design. Use the original projected
iteration for a common radius when a Gram matrix is already available.

For a full rank signal design A, contrast f and nuisance design B, start
with w = A (AᵀA)⁻¹ f. Let Q have orthonormal columns orthogonal to A and
spanning the residuals of B. Pass the response wᵀB as a matrix with one
row per equally sized group, Z = QᵀB with columns in the same flattened
order, variance wᵀw, group limits r and positive noise multiplier z.

```python
import numpy as np
from group_bias import contrast

w = np.array([.5, .5])
Q = np.array([[1.], [-1.]])/np.sqrt(2.)
B = np.eye(2)
fit = contrast((w@B).reshape(2, 1), Q.T@B, w@w, [.5, .1], 1.645)
weights = w-Q@fit['correction']
assert abs(weights.sum()-1.) < 1.e-10
```

For correction c the margin is z √(wᵀw + cᵀc) + Σⱼ rⱼ ‖(wᵀB − cᵀZ)ⱼ‖.
The code minimizes this sum with one second-order cone per norm.
For any p with group norms at most r and ‖Zp‖ ≤ z, the support function
inequality and Cauchy–Schwarz give the lower bound
wᵀBp + √(wᵀw) √(z² − ‖Zp‖²). Inspect `status` and `upper - lower`.
The bounds are recomputed from the iterates in floating point. Rescale
poorly conditioned designs and check the gap before using the correction.

With a fixed Gaussian model, prespecified contrast and limits, subtract
`upper` from the corrected estimate for a one-sided lower limit with
coverage at least Φ(z). Choosing limits or weights from the observed
response requires separate calibration.

Original implementation under the repository license. Requires NumPy,
SciPy and Clarabel. Run `python -m pytest -q test_group_bias.py` here.
