# Steady tube flow with a varying pressure law

Integrate a compressible, inviscid stream along a prescribed nozzle or
field line. The pressure may depend on position and density. A JAX
callback supplies pressure divided by density. Use the analytic
[isothermal solver](../isothermal_tube/) for a constant ratio.

```python
from methods.pressure_tube.march import march

q, speed, valid = march([0., 0.], [0., -.4], 0., 2.,
                        lambda i, q: 1., accelerating=True)
assert valid
```

Pass vectors of log cross section and potential in path order, then
the initial log density and positive speed. All logs are natural, with
fixed reference units. Potential and pressure divided by density have
units of speed squared. The callback is evaluated at the integer node
index and a scalar log density. Enable JAX float64 before calling.
Use `vmap` over paths and `jit` the surrounding calculation.

For q = log density and g = P/ρ, integrate d(v²/2 + Φ + g) + g dq = 0.
Mass conservation fixes Δq = −Δlog A − Δlog v. Use a trapezoid for
g dq and bisect in the magnitude of Δlog v on [0, max_jump].
The residual must cross from negative to positive with a single
isolated root. The derivative uses the implicit equation there.

Choose one speed direction per call. To start at a known regular sonic
point, trace each branch separately. Supply its speed and density.
Check the returned flag before using any output. A failed bracket can
indicate a coarse step, a wrong branch or an inaccessible state.
A passing flag checks the numerical steps only. Inspect root
uniqueness, refine the mesh and verify the sonic condition separately.
The method assumes smooth states, positive pressure and a finite
closure over each whole bracket. It does not solve for shocks, an
energy source or a global boundary condition.

Run `JAX_ENABLE_X64=1 python -m pytest methods/pressure_tube` with
JAX, NumPy and pytest. The synthetic examples check sonic branches,
varying temperature, polytropic convergence and gradients. This is an
original discretization of the steady momentum equation under the
repository license.
