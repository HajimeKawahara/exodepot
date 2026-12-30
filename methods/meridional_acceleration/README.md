# How much acceleration does a meridional return flow require?

Use the steady axisymmetric velocity of
[shaped overturning](../shaped_overturning) in a constant-density shell.
For cosine of colatitude μ, let q = μh − (1−μ²)h′/2. The radial and polar
speeds are (C/r² − u)q and u sin θ h. The speed u and coefficient C come
from [spherical overturning](../spherical_overturning). Supply h, h′ and
h″ at the same μ. Each input broadcasts with the others.

```python
from methods.meridional_acceleration.cell import motion

v = motion(2., 1., 0., 8., 1., 0., 0.)
assert v.radial == 2. and v.radial_acceleration == -4.
```

The last two outputs are radial and polar components of the material
acceleration including the curvature of the basis. Use a physical radius
and consistent speed and length units. If the radius is normalized by a
reference length and C uses those same radii, divide the last two outputs
by that length. Use one-sided derivatives at a piecewise smooth turn.
Interface jumps, body forces, time dependence, azimuthal motion and
rotating-frame terms require separate treatment. A finite residual gives
a force requirement. It does not establish a mechanism for that force.

Run `python -m pytest -q methods/meridional_acceleration` from the depot.
The test compares the spherical equations with a complex-step directional
derivative of the Cartesian velocity.
