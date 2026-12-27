# Meridional overturning with steady mass continuity

Given a horizontal velocity in each shell, what radial motion closes the
circulation? Use colatitude θ from a common axis and set vθ = u sin θ,
with positive u towards increasing θ. Density ρ and u are constant within
each shell. Require zero flow through the outer sphere.

The continuity equation for vr = U(r) cos θ gives
d(r²ρU)/dr = −2rρu. Integrate inwards from the outer face. To seal both
boundaries remove the uniform offset in u weighted by ρ Δ(r²). This
preserves all speed differences. With an open base the specified speeds
are used unchanged.

```python
import numpy as np
from methods.spherical_overturning.flow import overturn

f = overturn([1., 2., 3.], [5., 3.], [4., 2.])
np.testing.assert_allclose(f.speed, [1., -1.])
np.testing.assert_allclose(f.flux, [0., -15., 0.])
np.testing.assert_allclose(f.coefficient, [1., -9.])
```

Radii increase from the inside. Use consistent length, density and speed
units. Flux at a face is r²ρU in mass per time. The outward rate through
a polar cap is π sin²θ times this flux. In each cell recover U from
coefficient/r² − speed. Equivalently the velocity vector is
(coefficient/r²) cos θ times the outward radial unit vector minus speed
times the polar axis unit vector.

This is a kinematic full-sphere solution with continuous normal mass
flux. Radial velocity may jump at a density discontinuity. It does not
solve for pressure, stress, heating or species transport. A restricted
cap generally exchanges mass across its side. Avoid extreme dynamic
ranges that compromise floating point summation.

Original NumPy implementation under the repository license. Run
`python -m pytest -q methods/spherical_overturning` from the root.
The tests integrate transport through the faces and sides of polar caps.
