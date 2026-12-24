# Rank model extensions with bounded nuisance steps

Can a candidate improve a fit when a baseline parameter is already at its
limit? Use float64, NumPy, SciPy, JAX and OrthRAMP. Supply the residual
(data minus baseline), the baseline Jacobian and one response per column.
Include the detector model and apply the same whitening to all three.

```python
import jax
import numpy as np
from methods.bounded_steps.extensions import rank_steps

jax.config.update("jax_enable_x64", True)
out = rank_steps([2., 1.], [[1.], [0.]], np.eye(2), -1., 0.)
np.testing.assert_allclose(out["projected"], [0., 1.])
np.testing.assert_allclose(out["gain"], [3., 1.])
```

Here the first column is parallel to the fitted parameter. OrthRAMP
projects it away. The upper bound prevents a positive nuisance step,
so the first candidate gives the larger feasible reduction in χ².

Pass finite lower and upper bounds relative to the current parameter
values. The candidate limit defaults to one. Each candidate gets a
separate fit. Rows of `steps` end with its amplitude. `null` gives the
refitted baseline step. `gain` uses this bounded null as reference.
`projected` uses the unconstrained null and `q` is the squared normal
response. Their ranking can differ in either direction.

The tangent bound on lost gain for a feasible least squares solution
is twice the support of its feasible displacements along the residual
correlations. `error` sums the two bounds for each comparison, subject
to roundoff. Large gaps raise an exception. Rescale ill-conditioned
columns and the corresponding bounds together. Coefficients can be
nonunique. Refit nonlinear models and check predictions on separate data.
For splitting an existing bounded coefficient between two columns, see
[bounded_split](../bounded_split/).
