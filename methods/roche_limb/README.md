# Contact with the limb of a rotating star

Where can the projected edge touch a circular occulter? Use the outward
normal as the parameter. Positive z points toward the observer. Lengths
are in equatorial radii, angles in radians. For example, these centers
give the boundary for first and last contact of a disk with radius 0.1.

```python
import numpy as np
from methods.roche_limb.limb import tangent

a = np.linspace(0, 2*np.pi, 1025)
p = tangent(a, [0, 0.6, 0.8], 0.2)
centers = p[:, :2] + 0.1*np.column_stack((np.cos(a), np.sin(a)))
```

Use [roche_projection](../roche_projection) for specific sky rays.
Both use a point mass, rigid rotation and the same potential and spin.
The normal angle differs from the position angle of the tangent point.
An inward offset works for a disk smaller than the local radii of
curvature. Check this condition and resolve contact near grazing angles.
These points do not give the fraction of light blocked or a trajectory.

## Method

Write the outward sky normal as $n$, spin as the unit vector $s$,
$w=\Omega^2 R_{eq}^3/(GM)$, $x=wr^3$, and $u=n-x(n\cdot s)s$.
The potential gradient pointing outward is parallel to $n$ when the
radius vector is $r u/|u|$. Let $c=u\cdot s/|u|$. Solve
$1/r+wr^2(1-c^2)/2=1+w/2$ between the pole and equator. The derivative
of the left side times $r^2$ is
$-1+x(1-c^2)+3x^2 c^2(1-c^2)/(1-x)$, negative for $0\le x\le0.4$.
Bisection includes the limiting sphere and axial views.

This implementation arose from an observation geometry check. It uses
only NumPy. Tests use the sibling intersection solver and synthetic
inputs. Run `python -m pytest -q methods/roche_limb` at the repository
root. Check signs, units and angular resolution when adapting.
[Method evidence](../../mceg/contracts/roche_limb.yaml) · [License](../../LICENSE).
