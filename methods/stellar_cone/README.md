# Angular quadrature for an offset stellar disk

Integrate the illumination of an axisymmetric absorber when its axis
misses the center of a uniform circular source. Straight rays and a
constant source radiance are assumed. The integrand after removing
the source mask must depend on the polar cosine alone. This reduction
does not preserve an azimuthal velocity, spots or limb darkening. For
a resolved emitter see `methods/surface_irradiation`.

```python
import numpy as np
from methods.stellar_cone.cone import cone_quadrature

radius, separation = 0.3, 0.16   # radians
mu, w = cone_quadrature(radius, separation, order=24)
dilution = np.sin(radius / 2)**2
mean_intensity = dilution * (w @ np.exp(-0.2 / mu))  # unit source intensity
```

`ring_fraction(mu, radius, separation)` returns the azimuth fraction
inside the cone, using the spherical law of cosines. It accepts either
hemisphere. To use an existing uniform-sky rule, multiply each ring
weight by this fraction. By contrast, `cone_quadrature` includes it
and normalizes the weights to one. The latter requires the entire
source in the forward hemisphere. It splits complete and partial rings
and refines the latter near a pole. The node count varies. Increase
the order for a sharp transmission edge. Very small angular distances
or grazing rings can be unresolved in double precision. Check a
solid-angle or cosine moment and refine before reuse.

Derived from spherical geometry. Python and NumPy, repository license.
Run `python -m pytest -q methods/stellar_cone/test_cone.py` from the root.
