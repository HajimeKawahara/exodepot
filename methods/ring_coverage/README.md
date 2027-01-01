# Does a high band extend around a full rotation?

A positive ring-mean contrast can come from a short arc. Compare the
central field with both flanks at the same longitude. Supply three
periodic longitude grids (radians) and three arrays with the same
leading dimensions and longitude last. The grids can differ in
resolution, phase and sample order.

```python
import numpy as np
from ring_coverage import coverage

x = np.arange(4)*np.pi/2
center = [-1., 0., 1., 0.]
flat = [0.]*4
fraction, gap, minimum = coverage([x]*3, [center, flat, flat])
np.testing.assert_allclose([fraction, gap, minimum], [.5, .5, -1.])
```

The first result measures the fraction of a turn for which the
central ring exceeds both flanks by strictly more than `margin`.
The second measures the largest gap in turns, including gaps crossing
longitude zero. The third is the minimum raw excess over the higher
flank. Require `minimum > margin` for strict continuity. A point
contact can give unit coverage without satisfying that condition.
Negate all three fields to check a low band.

For periodic linear interpolation, merge the three knot sets and
solve both linear inequalities inside each cell. Two crossings can
bound one accepted interval even when neither endpoint passes.
With `nearest=True`, use nearest-center cells separated at the
midpoints. Endpoint ties have zero length. Both conventions depend on
the adopted interpolation. The method does not recover subpixel
structure or test a wandering band. Numerical ties close to the margin
need a tolerance chosen in physical units.

Run `python -m pytest -q methods/ring_coverage` from the repository
root. The implementation requires NumPy. Synthetic checks include
offset irregular grids and a dense reference calculation. Developed
for pressure maps on latitude rings under the repository MIT license.
