# Many stellar components in a signed transit contrast

Can any mixture of cool spots, quiet star and faculae change a measured
spectral slope by the required amount? Maximize a signed sum of ratios.
Where [stellar_contamination_bound](../stellar_contamination_bound)
tests one component at a time, this calculation allows simultaneous
components. It uses the full flux spectra in each ratio.

```python
import numpy as np
from mixture import support

# Each intensity column is relative to the quiet photosphere.
components = np.array([[.42, 1.2], [.6, 1.14]])
quiet = np.ones((2, 1))
disk = np.column_stack([quiet, .90 + .10 * components])
chord = np.column_stack([quiet, .95 + .05 * components])
q = np.array([1., -1.]) * [9200., 9600.]
b = support(q, disk, chord)
print(b.value, b.upper, b.disk, b.chord)
```

Here the disk can have up to 10% total active area in any combination
and the chord up to 5%. Supply spectra as columns. Each region can
take any convex combination of its columns. Weights are constant over
wavelength. A shared spot temperature or simultaneous information about
the disk and chord can restrict these combinations further. The larger
independent set still gives an upper bound. The numerator must be
nonnegative and the denominator strictly positive. Include a quiet
vertex only when it is admissible.

The input q contains the product of the planet depth and the signed
statistic weights. The returned value is attainable at the supplied
disk weights and chord column. Negate q to bound the minimum. For an
offset constraint, subtract a multiple of the offset statistic before
bounding the slope, then restore the largest allowed contribution
of that multiple. Bounds have the units of the statistic.

## Derivation

At fixed disk spectrum the objective is linear in the chord fractions.
Consider each chord vertex separately and multiply its spectrum into
q to get h. Write each disk column as a positive scale s times a
normalized spectrum a. Given disk fractions p, introduce fractions
λ proportional to p times s. Then the score is

```
(sum_j λ_j / s_j) sum_i h_i / (sum_j λ_j a_ij).
```

Normalization removes grey variation before bounding the second factor.
For positive terms, convexity bounds each reciprocal above by the
mixture of the vertex reciprocals. For negative terms use the tangent
of the reciprocal at the midpoint of the channel range. This lower
bound becomes an upper bound after multiplication by a negative weight.
Both factors are now linear in λ and the first is positive.

Their possible pairs form a planar convex hull. For any fixed first
coordinate the largest product is on the upper boundary. Check all
vertex pairs and maximize a scalar quadratic on each segment. Recover
a feasible p proportional to λ divided by s and evaluate the original
score. Also check the vertices and the uniform disk mixture.

The bracket can be loose for large spectral changes. A loose upper
bound does not show that the requested contrast is reachable. Split
the disk simplex for tighter bounds. The inequalities hold in real
arithmetic and do not cover floating-point rounding or uncertainty
in spectral templates.

Original implementation under the repository MIT license. With NumPy
and pytest, run the exact grey and interior limits and a dense simplex
comparison from the repository root.

```sh
python -m pytest -q methods/stellar_mixture/test_mixture.py
```
