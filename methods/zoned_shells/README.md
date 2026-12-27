# Ordered paths in a zoned spherical atmosphere

How long does a straight ray spend in each layer when different latitude
bands have different radial grids? This NumPy routine partitions a chord at
spheres and cones. Use it to set up fixed geometry for a transfer solver.
The same construction works for zones of illumination if the symmetry axis
points toward the light source.

```python
import numpy as np
from paths import zoned_shell_paths

# Light travels toward increasing z. The two polar caps are empty.
paths = zoned_shell_paths(
    radii=[[1.], [1., 7.], [1.]], cuts=[-.6, .6],
    impact=[4., 0.], projection=0., cosine=1.,
)
np.testing.assert_allclose(paths.length.sum(axis=1), [6., 0.])
```

The axis is parallel to the rays in this example. At impact 4, a boundary
lies at $z/\sqrt{16+z^2}=\pm 0.6$, or $z=\pm 3$. The central ray starts
at the near surface of the opaque core and only crosses the empty cap.

## Convention

For a unit axis $a$ and ray $r(z)=r_0+zd$ with $d$ a unit vector normal
to $r_0$, give $b=|r_0|$, $p=a\cdot r_0$ and $u=a\cdot d$ as impact,
projection and cosine. Supply the cosine of the polar angle for each cut $c$.
The zone coordinate is $(p+uz)/\sqrt{b^2+z^2}$. A boundary satisfies
$(u^2-c^2)z^2+2puz+p^2-c^2b^2=0$. Sort both candidate roots with the
radial crossings and assign the midpoint of each interval to a zone.
A tie belongs to the higher zone. A tangent to the core traverses both sides.

Concatenate layer arrays in zone order, with the innermost layer first
within each zone. Use `paths.layer` to gather extinction per unit length
and multiply by `paths.length`. Keep repeated indices in flight order for
transfer. Reverse that order for a solver expecting the observer side first.
The surface cosine provides the lower boundary location on rays that hit
the core. It is NaN on other rays. All lengths must use one unit.

To evaluate projected velocities or other position-dependent fields,
pass `return_start=True`. For each positive length the interval along
the ray runs from `start` to `start + length`. The signed coordinate
is zero at closest approach and increases toward the observer. Empty
zones can leave gaps between intervals. Padding has zero length and
zero start. The default three-array return is unchanged.

To use the ordered ray lengths from [ExoJAX](https://github.com/HajimeKawahara/exojax/pull/862),
pass `shell_paths=exojax.rt.spherical_shell_paths`. The callback receives the
union of radial edges from outside in, plus the impacts. Its ordered lengths
and core mask locate the radial crossings. Cone clipping, zone assignment
and output packing still use NumPy on the host. Use 64-bit geometry for
grazing rays. Cumulative sums can lose the distinction between very
close edges. The NumPy-only path remains available for independent checks
and installations without the ExoJAX function.

## Scope and checks

This is analytic Euclidean geometry with piecewise spherical boundaries
and a shared opaque core. It omits refraction and finite beam size.
Use well-scaled lengths. Numerical roundoff can change segment counts at
grazing incidence. Batch large grids over rays. Output width depends on
the intersections. For differentiable paths on one concentric grid, see
[spherical shell transfer](../spherical_shell_transfer/).

Run `python -m pytest -q test_paths.py` here with NumPy and pytest.
The optional ExoJAX check compares layer order, lengths and surface cosines.
The synthetic tests include double crossings, the linear limit, different
outer radii, axis reversal and an independent midpoint quadrature.
