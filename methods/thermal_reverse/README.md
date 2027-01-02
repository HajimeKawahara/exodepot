# Inverse collision rates from thermal level potentials

Given collisional de-excitation rates, construct the matching excitation
rates in a statistical equilibrium calculation. Supply $E_i/k_B$ in K in
nondecreasing order and positive weights. Give the strict lower triangle
of a matrix indexed by source and destination. Leading axes broadcast
with the kinetic temperature. The output keeps the rate units and has a
zero diagonal.

```python
import jax
import numpy as np
from methods.thermal_reverse.rates import collision_matrix

with jax.enable_x64():
    rates = collision_matrix([[0, 0], [4, 0]], 2000., [0, 3500], [2, 8])
    np.testing.assert_allclose(rates[0, 1], 16 * np.exp(-1.75))
```

For $i<j$ use $C_{ij}=C_{ji}\exp(h_i-h_j)$ with the dimensionless
[ExoGibbs potentials](https://github.com/HajimeKawahara/exogibbs/blob/f839b668bf4bc00614a13ed17f2c871f98b47e51/src/exogibbs/thermo/levels.py).
The parent potential cancels. This enforces detailed balance with a
thermal collider. Add radiative and other driving rates separately before
solving for populations. The [GTH example](test_thermal_reverse.py)
tests thermal populations and departure under external excitation.
See [Gibbs and GTH](../lte_gibbs_gth) for the equilibrium limit.

For either direction, use `reverse_rate(forward, h_to - h_from)`.
Multiplying twice by the half exponential keeps a representable product
when the full exponential overflows or underflows. The [term split](../term_collision_rates/)
uses this same rule. At a zero rate the one-sided slope is the multiplier
when representable. A multiplier above the floating-point range gives a
zero tangent there. Check rate derivatives separately at extreme gaps.

Use consistent statistical weights and a common collider convention.
Check for NaN on invalid inputs and for underflow at large energy gaps.
Disconnected rates can leave populations undetermined. This calculation
supplies no ionization law or radiation field.

Developed for exojax-escape under the MIT license. Run with JAX, NumPy,
the linked ExoGibbs revision and pytest from the repository root.

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/thermal_reverse/test_thermal_reverse.py
```

[Scoped MCEG record](../../mceg/contracts/thermal_reverse.yaml)
