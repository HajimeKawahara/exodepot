# Thermal detailed balance in ExoGibbs

Use [`reverse_rate`](rates.py) with the existing `lte_level_potentials`.
For a transition i → j pass the dimensionless difference h_j − h_i.
The [matrix example](test_thermal_reverse.py) takes de-excitations only.
Add radiation separately before [GTH](../differentiable_gth/).

At [402f252](https://github.com/HajimeKawahara/exodepot/tree/402f2520977a56007510c19504a0fc7b99202f55)
reversing twice lost an excitation of 1e−300 at a gap of 780 kT.
The LS path also gave a zero slope at zero excitation for a finite
multiplier. [33da084](https://github.com/HajimeKawahara/exodepot/tree/33da0849f0e4f0a77380b8313ab141940cb61341)
recovers the rate and the analytic slope exp(0.5)/2 in separate
[float64 tests](../term_collision_rates/test_rates.py).

Next, check both input directions against Boltzmann currents and their
temperature derivatives in ExoGibbs. A slope beyond the floating-point
range remains unresolved. Restrict this rule to thermal level transitions.
