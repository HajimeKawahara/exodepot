# Interpolation on a grid with a missing corner

A simulator may supply every row on a rectangular grid except for a common
prefix of shorter rows. When fitting spectra, interpolating through a filled
hole can assign likelihood to an uncomputed atmosphere. This method uses
only solved knots and partitions a uniform prior over the retained cells.

For increasing coordinates `x, y` choose an interior knot pair `(a, b)`.
Exclude `x > a` **and** `y < b`. Mark every channel there with NaN. Keep
all other entries finite. Arrays have shape `(len(x), len(y), ...)`.
Omit the corner for a complete table. The interpolator returns NaN outside
the supported region. Use the same units for knots, query and prior.

```python
import numpy as np
from grid import boxes, surface

x = np.arange(6.)
y = np.arange(5.)
v = x[:, None]**2 + y[None, :]
v[4:, :1] = np.nan
s = surface(x, y, v, (3., 1.))
assert np.isclose(s([2., .5]), 4.5)
assert np.isnan(s([4., .5]))
lo, width, mass = boxes([0., 0.], [5., 4.], (3., 1.))
np.testing.assert_allclose(mass, [3/18, 15/18])
```

The short rows use a spline on the common prefix of x. The remaining rows
use all x. For y below b, combine these row values along the entire y
axis. For y at or above b, use only the full rows. Both sides therefore
share the spline at b. The value is continuous there, but the normal
derivative can jump. SciPy supplies not-a-knot slopes, with linear and
quadratic limits for two and three knots. ExoJAX evaluates the cubic
Hermite weights in JAX. Check for overshoot against withheld solutions
and verify the result at higher resolution before using gradients.

`boxes` returns disjoint interiors, lower box first. The given bounds must
already lie within the outer grid. Extra independent uniform coordinates
have common bounds across boxes. For a uniform unit cube draw u, evaluate
the likelihood at every `lo[k] + width[k]*u` and sum with weights
`mass[k]`. For a posterior sample of u, draw a label with probabilities
proportional to the same weighted likelihoods. This avoids a trajectory
crossing the missing corner. A shared cube can still have multiple modes.
Check mixing and the posterior weight of each box. This construction
conditions on the specified domain and says nothing about whether
solutions exist beyond it.

Original implementation for ExoFamily studies under the repository MIT
license. Requires NumPy, SciPy, JAX and ExoJAX with the Diffgrid Hermite
evaluator. Use double precision for the synthetic checks.

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/corner_grid/test_grid.py
```

[Scoped MCEG record](../../mceg/contracts/corner_grid.yaml)
