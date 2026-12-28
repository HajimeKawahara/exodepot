# Bound the missing normal stress at a sharp interface

Can a conserved normal mass flux balance a pressure jump without
exceeding the sound speed on either side? Supply positive pressure
and mass density arrays in consistent units. Pair the two states at
each position along axis zero. Each position is independent.

```python
from methods.normal_stress.bound import stress_floor

gap, excluded = stress_floor([2, 1], [2, 1])
assert abs(gap - 1/6) < 1e-14 and not excluded
```

The normal momentum flux difference is ΔP + j² Δ(1/ρ) at shared
mass flux per area j. With c² = γP/ρ, the allowed interval for j²
runs from zero through γ min(Pρ) using both sides. An affine
function changes sign on that interval or is closest to zero at an
endpoint. The first output is the resulting minimum absolute mismatch
in pressure units. The second flags a mismatch for every finite speed,
even without the cap. Equal pressure allows zero flow.

This is a necessary condition at fixed states. It allows sonic flow
and leaves energy, entropy and any global constraints on j unchecked.
A positive gap can also signal a sampling or interpolation problem.
Compare states at the same spatial coordinate. Use well-scaled units
and check near-zero differences against input and rounding errors.

The test is based on inviscid normal momentum conservation.
Run `python -m pytest -q methods/normal_stress` from the repository root.
