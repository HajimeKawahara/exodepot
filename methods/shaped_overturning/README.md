# Project an angularly concentrated meridional circulation

How does a circulation concentrated in latitude shift radiation along a ray?
Use the shell solution from [spherical_overturning](../spherical_overturning).
Let μ be the cosine of colatitude from the circulation axis, and h a
differentiable weight. Multiply the meridional velocity by h(μ).
Continuity then requires multiplying the radial amplitude by
q = −½ d[(1−μ²)h]/dμ. In a shell with speed u and coefficient C,

    vθ = u sin θ h(μ)
    vr = (C/r² − u) q(μ)

This preserves the normal mass flux across each interface. A polar cap
ending at μ carries π (1−μ²) h(μ) times the original shell flux coefficient.
Use one angular law across shells, or superpose several separately closed flows.

```python
from methods.shaped_overturning.projection import project
from methods.spherical_overturning.flow import overturn

flow = overturn([1., 2., 3.], [5., 3.], [2., -1.])
a, c = project(1.2, -.5, .7, .8, .6, lambda m: (1-m*m, -2*m))
redshift = a * flow.speed[0] + c * flow.coefficient[0]
```

Pass the impact parameter, ordered segment endpoints relative to closest
approach, projection of the impact vector onto the axis, and cosine of the
angle between ray and axis. Use the shell radius unit for all lengths.
The average velocity is positive away from the observer. Arrays broadcast.
Split at shell boundaries. Increase the Gauss order or subdivide near
sharp gradients. A single mean velocity ignores variation in line opacity
along the segment. There is no momentum or energy closure.

Original NumPy implementation under the repository license. Run
`python -m pytest -q methods/shaped_overturning` with SciPy available.
See the [synthetic checks](../../mceg/contracts/shaped_overturning.yaml).
