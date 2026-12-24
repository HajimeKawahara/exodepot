# Two Planck intensities with a common brightness temperature

Bound a signed combination of two monochromatic radiances when the
temperature is unknown but bounded. Each intensity is normalized to
its value at the maximum temperature. The bound also holds for any
mixture of thermal spectra with nonnegative weights summing to one.
This can check a common-temperature assumption in a fixed transfer
operator or the color of unresolved thermal components.

```python
import jax
from methods.planck_pair.thermal_pair import support

with jax.enable_x64():
    x, y, achieved, ceiling = support([100., 200.], 210., 1., -1.)
```

Use increasing wavenumbers in inverse cm, maximum temperature in K
and broadcastable weights on normalized radiances.
To maximize a linear combination of unnormalized radiances multiply
each weight by the corresponding maximum radiance first. Keep the
frequency or wavenumber convention consistent when forming weights.

With z = hcν₁/(kT) and r = ν₂/ν₁ > 1, each normalized radiance is
proportional to 1/expm1(z) or 1/expm1(rz). As z increases, the log
derivative of the color slope dy/dx is coth(z/2) − r coth(rz/2) < 0,
since t coth(t) increases for positive t. Thus y is convex in x.
A positive coefficient of y places an optimum at an endpoint. A
negative one permits derivative bisection and a tangent upper bound
on the last bracket. ExoJAX supplies piB and JAX supplies its derivative.

Use float64 and moderate weights. The exponent at maximum temperature
must be between 1e−5 and 100. The bounds are numerical and assume exact
arithmetic in the derivation. They do not cover broad bands, optical
depth changes or the validity of a common temperature.

Install ExoJAX, JAX and pytest. Run
`python -m pytest -q methods/planck_pair/test_thermal_pair.py`.
[Scoped MCEG record](../../mceg/contracts/planck_pair.yaml)
