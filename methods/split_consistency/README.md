# Agreement of parameters measured in two independent samples

Check whether separate fits of a linear response improve χ² over a shared
fit. Each sample may constrain only a subspace. Supply real normal equations
after whitening and eliminating sample-specific nuisance parameters. This
uses NumPy and SciPy.

```python
from agreement import disagreement

# Two unit-error observations of a common mean
q = disagreement([[1.]], [3.], [[1.]], [1.])
assert q.dof == 1
assert abs(q.chi2 - 2.) < 1e-12
```

For normal matrices A, B, whiten A + B and diagonalize A in the retained
coordinates. Along each direction, let p be the fraction of information
in the first sample. Project the two data scores Xᵀy onto the direction,
giving u and v. Separate estimates are u/p and v/(1−p). Subtract them
and divide by the standard error 1/√(p(1−p)). These pulls have independent
unit Gaussian noise for fixed designs and independent whitened Gaussian
observations. The sum of squared pulls is the cost of enforcing agreement
in those directions. Zero degrees of freedom means there is no comparison.

Set relative eigenvalue and information overlap thresholds before inspecting
the scores. Rescale badly conditioned columns and test threshold sensitivity.
The null assumes that discarded combined modes are absent or have no signal.
Only compare identical coefficient definitions and units. A shared prior,
overlapping data and estimated noise can invalidate nominal probabilities.
Pulls in degenerate eigenspaces can rotate.

Original implementation under the repository license. Run
`python -m pytest -q test_agreement.py` to check against independent least
squares fits, partial overlap, the null covariance and invalid normals.
