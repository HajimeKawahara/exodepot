# Shared amplitude with independent Gaussian mixtures

Several observations share one template amplitude, but each has its own
uncertain noise covariance. For example, each spectrum may have an
independent Gaussian nuisance scale drawn from a discrete prior.

For each block and component, supply the template score b, its squared
norm q and the log prior mass plus the log likelihood at zero signal m.
The component log contribution at amplitude a is m + a b − a² q / 2.
Include all covariance log determinants in m. The final two axes index
blocks and components. Leading axes broadcast. Use −∞ mass to pad a block.

Sum components within a block, multiply the block likelihoods at the
same a, then integrate a under a uniform prior on finite bounds. The
result is the log ratio to the same mixture at zero amplitude. The cost
is linear in the number of components per block at fixed quadrature order.

```python
from methods.mixture_amplitude.mixture import log_ratio

b = [[2., 1.], [-1., 0.]]
q = [[3., 2.], [1., 1.]]
m = [[-3., -4.], [-1., -2.]]
assert abs(log_ratio(b, q, m) - log_ratio(b, q, m, order=96)) < 1e-10
```

For [Gaussian scale grids](../gaussian_scale_path), retain data and
template as the first two Gram columns. Then b = G₀₁, q = G₁₁ and
m = log prior mass − (G₀₀ + log determinant)/2 up to block constants.
With one component per block, sum b and q and use
[uniform_amplitude](../uniform_amplitude) for an analytic reference.

Assume conditionally independent blocks, each with response
and covariance fixed at each scale. A scale shared between observations
requires a joint block. Use representable float64 products and small
batches. Fixed Gauss-Legendre rules can miss narrow peaks. Increase
the order and compare to independent integration where needed.

Original NumPy and SciPy implementation under the repository license.
Run `python -m pytest -q methods/mixture_amplitude` from the repository root.
