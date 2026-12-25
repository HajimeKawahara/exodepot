# Interpolate a table sampled along axes and selected interactions

A forward calculation can be too expensive to run on a full Cartesian
grid. Pick one reference point, vary each coordinate alone and add
sections for pairs or larger groups of coordinates as needed. The same
set of interpolation weights can act on many output channels.

```python
import jax
import numpy as np
from methods.anchored_grid.interpolate import anchored_weights

knots = ([-1., 0., 1.], [-2., 0., 2.], [0., 1., 2.])
full = [0, 1, 2]
with jax.enable_x64():
    rows, weights = anchored_weights(knots, [1, 1, 1], {(0, 1): [full, full]})
    x, y, z = (np.array(g)[i] for g, i in zip(knots, rows.T))
    # Only 11 expensive evaluations in this example.
    table = x * y + z**2
    np.testing.assert_allclose(weights([0.5, -1., 1.2]) @ table, 0.94)
```

All indices are zero based. The returned rows use the original knot
indices. Keep unlisted axes at their reference values. Supply optional
sections with increasing axis numbers and one ordered index list per
axis. Include both endpoints and the reference index on each axis.
Sections may be coarser than their lower dimensional faces. Each face
through the reference must include all knots inherited from the section.

For each selected section, take the tensor product of the one-dimensional
spline weights after subtracting the indicator of the reference knot.
Add these contributions to the unit weight of the reference row.
The [corner grid](../corner_grid) supplies the ExoJAX Hermite evaluation
with SciPy spline slopes. Queries admit JAX differentiation inside the
box. Two or three knots give linear or quadratic interpolation.

**Check independent points.** A pure interaction can vanish on every
sampled section. The tests include a triple product missed by all pairs.
Spline weights can be negative. Check physical bounds and refine the
sections against held-out calculations. Exactness on sampled points alone
provides no bound on the error elsewhere.

Developed for exojax-escape under the MIT license. Run with NumPy,
SciPy, JAX, ExoJAX and pytest.

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/anchored_grid/test_anchored_grid.py
```

[Scoped MCEG record](../../mceg/contracts/anchored_grid.yaml)
