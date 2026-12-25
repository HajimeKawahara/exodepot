# A possible ExoGibbs example

A worked example could connect gas equilibrium to stationary level
populations. Keep the gas solver unchanged. Show how the normalized
level potentials preserve the chemical budget and how the kinetic solver
recovers the same answer under detailed balance. The [tests](test_levels.py)
cover a three-level atom in equilibrium with its dimer and synthetic
excitation of neutral Na in a curated gas.

The Na rates are illustrative. Before considering a public level solver,
try an independent multilevel dataset with consistent degeneracies,
partition coverage and collision rates. Compare the LTE limit and its
temperature derivative, then vary the radiation field at fixed abundance.
Keep the rate data and transfer model with the caller.
