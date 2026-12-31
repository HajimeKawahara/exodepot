# Adiabatic gradient of a supplied equation of state

Is an imposed lapse rate steeper than the local equilibrium adiabat? Supply a
vectorized solver that returns enthalpy per mass and volume per mass. Use gas
pressure for a gas-only equation of state. In SI, use K, Pa, J/kg and m³/kg.
For chemistry in equilibrium, conserve elements per mass and repeat the
equilibrium solve at every shifted state, including latent heat in enthalpy.

```python
from methods.adiabatic_gradient.gradient import gradient

r = gradient(300., 1e5, lambda t, p: (1000*t, 287*t/p))
print(r.adiabatic, r.from_volume, r.cp)  # near 0.287, 0.287, 1000
```

With specific enthalpy h, specific volume v and temperature T, dh = T ds + v dP.
The first estimate of d ln T / d ln P at fixed specific entropy is
(Pv − ∂h/∂ln P at fixed T) / (T cp). A Maxwell relation gives the second
estimate P (∂v/∂ln T at fixed P) / (T cp). Both use T cp = ∂h/∂ln T at fixed P.
Use the same conserved material in all five calls. Compare the two answers and
repeat with a smaller log step. Solver noise, a large arbitrary enthalpy zero,
a changing reference mass or a phase boundary can make either estimate unreliable.

The two estimates share a heat capacity. Agreement cannot validate that capacity.
A gradient alone cannot establish stability under changing elemental composition,
slow chemical relaxation, additional pressure support or other body forces.
Original NumPy implementation under the repository license.

```sh
python -m pytest -q methods/adiabatic_gradient
```

[Scoped MCEG record](../../mceg/contracts/adiabatic_gradient.yaml)
