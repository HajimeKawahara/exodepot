# Isothermal flow through a tube in a potential

Find either steady Mach number branch, including its slope at the sonic
point. Applications include Parker winds, siphon flow and nozzles in
magnetic flux tubes. Use a positive constant isothermal sound speed c and
positive cross section A. With potential per unit mass Φ, continuity
ρ v A = constant and the Bernoulli integral v²/2 + c² ln ρ + Φ give

    F(M) = (M² − 1)/2 − ln M
    F(M) = F(M₀) + ln(A/A₀) − (Φ − Φ₀)/c².

Call the right side D. It must be nonnegative. Supply a signed coordinate
s = ±√D, negative for subsonic and positive for supersonic flow. The caller
must check the boundary conditions, choose the branch and locate any
physical throat. For smooth derivatives through a throat pass a smooth s
directly. Differentiating a square root at D = 0 may otherwise fail.

```python
import jax
import jax.numpy as jnp
from tube import log_mach

jax.config.update("jax_enable_x64", True)
speed = 8. * jnp.exp(log_mach(jnp.array([-.2, 0., .2])))
```

The routine uses seven Newton steps in log Mach number, a local power
series near zero and an implicit JAX derivative. Enable double precision.
Use real, moderate inputs. Shocks, transverse support, variable temperature
and any thermal supply must be checked separately.

Original implementation of the steady isothermal equations under the
repository license. Run `python -m pytest -q methods/isothermal_tube/test_tube.py`
with JAX, SciPy and NumPy. Checks include an independent root finder and
a spherical transonic solution.
