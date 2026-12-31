# Can all residuals be small on a three-knot response grid?

Bound the smallest possible maximum of several outputs of an
[anchored interpolant](../anchored_grid/README.md). Supply the central
row, both ends of every axis and all four corners of each included pair.
Scale each coordinate so its knots are −1, 0 and +1. Use only axis and
pair terms, quadratic in each coordinate. The order of rows is arbitrary.
This implementation needs NumPy and SciPy.

```python
import numpy as np
from methods.section_bound.relax import lower_bound

x = np.array([[0.], [-1.], [1.]])
z = np.column_stack([x[:, 0] + 1., x[:, 0] - 2.])
fit = lower_bound(x, np.c_[z, -z], pieces=2)
np.testing.assert_allclose(fit["lower"], 1.5, atol=1.e-10)
```

A lower bound above a threshold excludes simultaneous agreement **on
the interpolant** within numerical accuracy. A lower value can be
inconclusive. Check a feasible point by evaluating your interpolant.
The returned `point` is just a starting guess. The returned `weights`
define a convex combination of columns whose minimum is bounded below.

Each axis increment and pair remainder has Bernstein control values on
each subinterval or rectangle. Their nonnegative basis weights sum to
one. The two marginals of a product of basis weights equal the endpoint
distributions. A linear program retains only these constraints. Even on
a tight bound a control value need not be attained at the associated
coordinate. Cycles can admit mutually inconsistent pairs. Increasing
`pieces` tightens the local enclosures at quadratic cost per pair.

The code rechecks the dual by normalizing output weights, subtracting
the equality constraints and adding each block's smallest reduced cost.
This check uses floating point. Rescale poorly conditioned inputs. Allow
a margin for roundoff and for solver tolerances. It supplies no bound on
interpolation error or on omitted interactions.

See [Bernstein relaxations](https://arxiv.org/abs/1509.01156) and
[pairwise consistency](https://people.csail.mit.edu/tommi/papers/SonGloJaa_NIPS08.pdf).
Developed for exojax-escape under the MIT license. Run
`python -m pytest -q methods/section_bound` from the repository root.
[Scoped MCEG record](../../mceg/contracts/section_bound.yaml)
