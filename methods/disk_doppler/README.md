# Doppler velocities on the visible dayside

Compute the projected rotation field on a partially illuminated spherical
emitter. In one right-handed frame supply directions to the star, observer
and north spin pole. Each may have any positive length.

```python
import numpy as np
from methods.disk_doppler.orbit import disk_velocity

d, unit_v = disk_velocity([1, 0, 0], [0, 1, 0], [0, 0, 1])
speed = 4.0 * unit_v   # recession, same units as equatorial speed
np.testing.assert_allclose(d.weight @ speed / d.weight.sum(), -16 / (3*np.pi))
```

The normals are in the input frame. For unit surface normal n, spin p
and outgoing direction z, recession is n · (p × z). A dimensionless
differential rotation law can multiply this field. For a separate wind,
subtract its dot product with z. Use the weights with specific intensity,
or pass the resulting shifts to [ray_doppler](../ray_doppler). Weights
integrate over projected area divided by the **full** disk area.

This rotation of [illuminated_disk](../illuminated_disk) covers parallel
rays, the visible dayside and light emitted locally. It omits eclipses,
the extra incident leg of Doppler shifts in reflection, and limb height.
The observer and source normalizations discard distance. There are no
nodes at new phase. The in-plane basis at full phase is arbitrary. Refine
the order to test sensitivity to map features or narrow lines. A line
centroid need not track the maximum of the summed profile.

Run `python -m pytest -q methods/disk_doppler` with NumPy and pytest.
The [record](../../mceg/contracts/disk_doppler.yaml) checks the sign,
moments, oblique axes and degeneracies on synthetic spheres.
