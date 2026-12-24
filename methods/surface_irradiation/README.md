# Irradiation from a moving extended source

At short orbital separations a planet sees a finite stellar disk.
Compute the direction, emission cosine, apparent solid angle, projected
solid angle and Doppler velocity for each source element. The convex
surface can rotate and its local spectrum can depend on viewing angle.

```python
import numpy as np
from rays import surface_rays

p = np.eye(3)
r = surface_rays(p, p, np.ones(3), np.zeros_like(p),
                 [0, 0, 3], [0, 0, -1], [0, 0, 4])
print(r.solid_angle, r.redshift)
```

Use positions in a common length unit and **surface** areas in its square.
With propagation direction $k$, separation $d$ and outward source normal
$n$, the weight is $d\Omega = \max(n\cdot k,0)\,dA/d^2$. The receiver
normal $f$ adds a factor $\max(-f\cdot k,0)$ to the projected weight.
For intensity sampled along each ray, sum with `solid_angle` and divide
by $4\pi$ for mean intensity. Sum with `projected` for incident flux.
Use `mu` to interpolate limb darkening. Invisible elements have zero
weights. Positive `redshift` is recession along the ray.

Assume an external receiver, a convex emitter and free propagation.
Supply the intensity separately. Refine the surface near the horizon
and at close approach. There is no occultation by other bodies, light
travel time, aberration or relativistic intensity transformation.

Developed for variable illumination in the exojax-escape experiments.
MIT license. Requires NumPy. Check the apparent area and incident flux
of a sphere and the vanishing relative shift in rigid rotation.

```sh
python -m pytest -q methods/surface_irradiation/test_rays.py
```

[Scoped MCEG record](../../mceg/contracts/surface_irradiation.yaml)
