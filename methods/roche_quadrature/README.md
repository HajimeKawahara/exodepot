# Integrating an unresolved Roche disk

Use positive area weights on the visible projection of a rigidly rotating
star. This supplies the denominator of an occultation or line-profile
model. Length is measured in equatorial radii and +z points to the observer.
For example, integrate a linear limb-darkening law on the projected disk.

```python
from methods.roche_quadrature.disk import disk
from methods.roche_projection.roche import project_roche

s, w = [0, .6, .8], .18
x, y, area = disk(s, w)
rays = project_roche(x, y, s, w)
flux_per_pi = area @ (.6 + .4 * rays.mu)
```

The weights sum to projected area divided by pi. For specific intensity
integrated over the visible surface multiply the sum by pi and the
squared angular equatorial radius. No extra direction cosine is needed.

[roche_limb](../roche_limb) gives a smooth boundary $b(a)$ as a function
of outward normal angle. Map $(t,a)$ to $b(a)\sin t$ for $0<t<\pi/2$.
The Jacobian is $\det(b,b')\sin t\cos t$. Use a periodic Fourier derivative,
the trapezoidal rule in angle and Gauss quadrature in $t$. This resolves
the square root near the limb and avoids counting exterior samples.
Use a unit spin, $w=\Omega^2 R_{eq}^3/(GM)$ in [0, 0.4], and increase
both orders to check a particular integrand. Sharp line structure and
occultation masks can require separate integration. No intensity law,
eclipse geometry or velocity model is assumed.

Run `python -m pytest -q methods/roche_quadrature` from the repository
root. Synthetic checks include a direct meridian integral, a spherical
limb law and rotation of a tilted star. Developed for a normalization
check. [Method evidence](../../mceg/contracts/roche_quadrature.yaml) ·
[License](../../LICENSE).
