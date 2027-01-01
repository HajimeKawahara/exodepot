# How much longitude variation follows a shared profile?

Scan many candidate curves on an ensemble of unrestricted maps. For
each curve, fit a mean and a signed amplitude on each latitude ring
of each map. Compare the sum of squares captured by the curve to the
total after subtracting the ring means. Rotating a template can test
how much agreement depends on its longitude.

```python
import numpy as np
from ring_power import ring_power

phi = np.tile(np.arange(8) * np.pi/4, 2)
labels = np.repeat([0, 1], 8)
basis = np.column_stack((np.cos(phi), np.sin(phi)))
maps = np.array([3 + np.where(labels, -1., 2.) * np.cos(phi)])
power, total = ring_power(labels, basis, maps, np.eye(2))
weight = np.array([1., 0.1])
print((weight @ power) / (weight @ total))  # cosine and sine fractions
```

Supply a basis row per pixel, a row per map and a coefficient row per
candidate. Pixels have equal weight within each ring. Apply nonnegative
ring weights in sorted label order and divide only for positive total
power. Pool the sums before taking a ratio. Using rows of a transposed
covariance root in place of centered random maps gives the corresponding
ratio of expected sums for a zero-mean field.

On one ring center the basis columns `X` and the map rows `Z`.
For coefficients `v` the captured power is `||Z X v||² / ||X v||²`.
Retain only the triangular factor of `Z X` to evaluate all numerators.
This handles irregular longitude sampling. A constant candidate on any
ring is unresolved. Check sparse rings and aliased harmonics separately.
The fraction is invariant under an overall sign reversal. It measures
map structure and gives no significance for a selected phase.

See [ring_product](../ring_product) for fitting an unknown shape.
Adapted from [DORAEX](https://github.com/HajimeKawahara/doraex) under
the [MIT license](../../LICENSE). Use NumPy. Run
`python -m pytest -q methods/ring_power` from the exodepot root for the
[phase and least-squares checks](../../mceg/contracts/ring_power.yaml).
