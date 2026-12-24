# Peak bounds for spectra with two continuous coordinates

A signed line contrast may be maximized over many profiles at every
width and shift. Even when the resulting envelope has kinks, one can
bound its maximum on a rectangle without assuming a unique mode.
This also works when an inner solver only brackets each contrast.

```python
import numpy as np
from hull import peak_bounds

def sample(points, level):
    x, y = points.T
    value = (-(x-.3)**2 - 2.*(y+.6)**2)[:, None]
    return value, value

bounds = peak_bounds(sample, [-1., 1.], [-1., 1.], [[2., 4.]], 7)
assert bounds[0, 0] <= 0. <= bounds[0, 1]
```

Give increasing vectors of edges. Each output uses the whole mesh or
a nonempty union of closed rectangles selected by a Boolean mask of
shape (nx−1, ny−1, k). At each level starting with zero, sample returns
two finite arrays of shape (number of points, k) enclosing the same
k functions. Points have columns x and y. Increase the inner accuracy
with level where possible. The result has k rows of lower and upper
bounds on the separate maxima.

For each output supply a nonnegative pair Cx, Cy. Each smooth member
whose supremum defines the function must have second derivatives at
least −Cx and −Cy along the respective axes, throughout each active
rectangle. Adding (Cx x² + Cy y²)/2 makes each member separately
convex and preserves this property under pointwise suprema. Bilinear
interpolation then bounds the function by its largest corner value
plus (Cx Δx² + Cy Δy²)/8. There is no mixed derivative requirement.
Discard a cell when this upper bound cannot beat the best sampled
lower bound. Bisect both axes in surviving cells. Four times as many
cells can survive each level for a flat objective with loose bounds.

The caller must justify the curvature and sampling bounds, include
roundoff margins as needed and cover the full domain of interest.
Use moderate scales in float64. NumPy operations use ordinary rounding.

Run `python -m pytest -q methods/peak_bounds/test_hull.py`.
[Scoped MCEG record](../../mceg/contracts/peak_bounds.yaml)
