# Distillation of LTE level potentials

[ExoGibbs PR #438](https://github.com/HajimeKawahara/exogibbs/pull/438)
merged [`lte_level_potentials`](https://github.com/HajimeKawahara/exogibbs/blob/f839b668bf4bc00614a13ed17f2c871f98b47e51/src/exogibbs/thermo/levels.py)
and a [three-level example](https://github.com/HajimeKawahara/exogibbs/blob/f839b668bf4bc00614a13ed17f2c871f98b47e51/examples/lte_gibbs_gth.py)
into `develop`. The gas solver stays unchanged.
[doc_ExoGibbs PR #21](https://github.com/HajimeKawahara/doc_ExoGibbs/pull/21)
explains the Gibbs energy increase using KL divergence in the
[Japanese original](https://github.com/HajimeKawahara/doc_ExoGibbs/blob/31dca6ca5ac76e6fb9c77db4bcd35d45abb66eab/ja/lte_gibbs_gth.tex)
and [English translation](https://github.com/HajimeKawahara/doc_ExoGibbs/blob/31dca6ca5ac76e6fb9c77db4bcd35d45abb66eab/en/lte_gibbs_gth.tex).

[The adapter](../levels.py) now imports the merged function. It still
expands species names, elemental and charge constraints and temperature
bounds. The [general GTH solver](../../differentiable_gth/) stays here.

## Merge check

Compared with the [original implementation](https://github.com/HajimeKawahara/exodepot/blob/6cab7b8c1361437a4dda94a7206a5c46e95cc5d1/methods/lte_gibbs_gth/levels.py)
at 1800, 2000, 2500 and 3500 K with JAX 0.10.0 on CPU in float64.
The two synthetic Na level potentials, their mole fractions at 1 bar
and their temperature derivatives were unchanged. The general GTH solver
matched the three-state example within 1e-14 relative for both fractions
and slopes. All nine local tests and three upstream tests passed.

The [original numerical record](https://github.com/HajimeKawahara/exodepot/blob/6cab7b8c1361437a4dda94a7206a5c46e95cc5d1/mceg/contracts/lte_gibbs_gth.yaml)
predates the import switch. A physical check still needs consistent level
data, partition coverage and collision rates.
