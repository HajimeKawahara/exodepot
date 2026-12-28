# An ExoGibbs example with frozen spectators

Pair [`gas.solve`](https://github.com/HajimeKawahara/exogibbs/blob/f839b668bf4bc00614a13ed17f2c871f98b47e51/src/exogibbs/api/gas.py) with a check that appending a row
of ones to the active formula matrix leaves its rank unchanged. For a
neutral ideal gas this guarantees that every allowed reaction conserves
molecule count. Use extensive amounts. Keep the choice of active species
and quench temperature with the caller.

At [9c68896](https://github.com/HajimeKawahara/exodepot/tree/9c688960f6b3c6147cecdfca2aa171ff7eec0321) with JAX 0.10.0 on CPU in float64, repeat the
[FastChem example](README.md) at 700, 900 and 1300 K crossed with 0.01,
1 and 10 bar. Compare with a five-species setup using the same FastChem
columns plus `He1` and a separate He constraint of 0.223. All nine pairs
converged. Maximum absolute differences were below 1.1e−11 for the four
active amounts and 1.4e−14 per K for their temperature derivatives.

The [synthetic tests](test_subset.py) also reject dissociation. The local
adapter drops metadata and temperature limits. Before offering a general
subset constructor, verify that reordered species retain their validity
limits and thermochemical source records. Nonideal mixtures remain open.
