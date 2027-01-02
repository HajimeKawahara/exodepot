# Closed statistical equilibrium in ExoGibbs

Consider one JAX function like [`populations`](gth.py) alongside the
[LTE example](https://github.com/HajimeKawahara/exogibbs/blob/f839b668bf4bc00614a13ed17f2c871f98b47e51/examples/lte_gibbs_gth.py).
Supply a closed, irreducible network of nonnegative rates per particle,
indexed by source then destination with a zero diagonal. Pass 1 for fractions or
the parent abundance from `gas.solve` for level abundances. Keep the
chemical solve unchanged. The caller supplies rates and holds the parent
total fixed during redistribution.

At [0f45416](https://github.com/HajimeKawahara/exodepot/tree/0f4541600535a3d424d3e700bbf8373059967d8d),
[thermal reverse](../thermal_reverse/) completed the example's downward
rates at 1800, 2000, 2500 and 3500 K. Fractions and temperature derivatives
in both JAX modes matched `gth_fractions` within 1e−14 relative on CPU
in float64 with JAX 0.10.0. The [driven example](uses/driven_levels.md)
checks a steady current outside LTE. Keep collision prescriptions, charge
balance and radiation transport separate.

The [O I check](../collision_coverage/uses/oxygen.md) extends the thermal
test to thirteen levels and a table of LS excitation coefficients.

Next, test the same two limits in ExoGibbs with no exodepot import.
Retain the [weak-level derivative and invalid-input checks](test_gth.py).
Large networks, accelerator precision and physical rate data remain open.
