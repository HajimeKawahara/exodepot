# Reflected light from the visible dayside

For a spherical reflector viewed at phase angle `alpha`, integrate specific
intensity over the exact overlap of the illuminated and visible hemispheres.
The result is normalized by the area of the **full** projected disk.
The star direction is (sin α, 0, cos α), the observer is on +z and the
relative azimuth between their outward directions is unsigned.

```python
import numpy as np
from lune import illuminated_disk

d = illuminated_disk(np.pi / 2)
# Unit surface reflectivity and unit beam-normal irradiance
intensity = d.mu_in / np.pi
np.testing.assert_allclose(d.weight @ intensity, 2 / (3 * np.pi**2))
```

For other scattering laws use the local incident and outgoing cosines and
relative azimuth, for example with ExoJAX direct-beam reflected intensity.
Apply the stellar solid angle and projected planet area separately. For a
resolved star, repeat for each incident direction and rotate the normals
into a common frame before evaluating a map or velocity.

Longitude spans the visible illuminated interval of width π − α. Gaussian
quadrature in latitude and longitude includes the cosine of latitude and
the observer projection. Refining the order checks angular convergence.
Point-source geometry applies per beam. There is no occultation, polarization
or surface height. This rule assumes parallel rays across the sphere and
has no nodes at new phase.

Run `python -m pytest -q methods/illuminated_disk/test_lune.py` from the
repository root with NumPy and pytest. The tests check the illuminated
area, Lambert phase integral, thin crescents and angle conventions.
See the [numerical record](../../mceg/contracts/illuminated_disk.yaml).
