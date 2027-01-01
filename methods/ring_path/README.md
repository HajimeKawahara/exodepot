# Can a band wind around the object if it changes latitude?

Input a finite array of local scores with trailing axes latitude
and longitude. For instance, subtract the higher of two flanks from
each central value after interpolating all rings to the same periodic
longitudes. Supply the seam only once. The score can also measure
a low band with the sign reversed.

```python
from ring_path import ring_path

fixed, path, independent = ring_path([[2, 2, 2, -1], [2, -2, 2, 2]])
assert (fixed, path, independent) == (-1, 2, 2)
```

For a strict margin test, compare each returned score with the margin
using `>`. The first result holds latitude constant. The second is the
best minimum along a closed route on the grid. It stays on one ring
through each longitude cell and can change to an adjacent ring at its
edge. Both incident nodes must pass. The third allows independent
latitude choices with no continuity requirement. Dynamic programming
tracks every start and end pair, retaining the best minimum after
each knot. Only matching pairs close the path around longitude zero.

When the score is the minimum of linearly interpolated differences,
include all interpolation knots. A passing path then clears both
flanks along each traversed horizontal edge, and along vertical edges
if the differences are interpolated linearly in latitude as well.
Finer longitude grids allow more changes. A failed path does not rule
out other interpolants, subpixel structure or curves that reverse in
longitude. The independent bound applies to the supplied candidate
rings at the knots. It cannot certify connection.

Run `python -m pytest -q methods/ring_path` with NumPy and pytest.
The checks include exhaustive enumeration of short cyclic paths.
This method complements [ring coverage](../ring_coverage/README.md).
Developed for latitude profiles under the repository MIT license.
