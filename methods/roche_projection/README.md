# Coordinates on a rotating Roche star

Given a position on the sky, find the visible point, effective gravity,
direction cosine and projected rotation velocity. This provides inputs
for a gravity-darkened transit or an occulted stellar line calculation.
Supply the local intensity law or atmosphere separately.

```python
from roche import project_roche

p = project_roche([0, 0.5, 1.2], 0, [0, 1, 0], 0.2)
print(p.visible, p.redshift)
```

Use the equatorial radius as length unit. The observer is at positive
$z$ and the unit spin vector follows the right hand rule. Redshift is
positive for recession. Multiply by $\Omega R_{eq}$ for a velocity.
With $w=\Omega^2 R_{eq}^3/(GM)$ and cylindrical distance $s$ from the
spin axis, the surface satisfies

$$1/r + w s^2/2 = 1 + w/2.$$

The polar radius is $1/(1+w/2)$. Gravity is the magnitude of the
effective potential gradient in units of $GM/R_{eq}^2$. For a chosen
gravity-darkening exponent, use the ratio to the polar gravity
$(1+w/2)^2$. The direction cosine uses the surface normal.

Along each sight line within the unit ball, the residual
$r^2-[1+w(1-s^2)/2]^{-2}$ is strictly convex for the implemented
range $0 \le w \le 0.4$. Find its minimum and bisect for the root toward
the observer. This works even when both intersections have negative
$z$. Treat a numerically tangent pixel as uncertain. Integrate over pixels
to resolve the silhouette.

This implementation assumes a point mass and rigid rotation. It omits
tides, external fields and differential rotation. Sky coordinates can
broadcast. Off-disk fields are zero. Developed for a stellar contamination
check in the exojax-escape experiments. MIT license. Requires NumPy.

Run the synthetic checks with pytest from the repository root.

```sh
python -m pytest -q methods/roche_projection/test_roche.py
```

[Scoped MCEG record](../../mceg/contracts/roche_projection.yaml)
