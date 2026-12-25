# Proposed LTE level potentials for ExoGibbs

[ExoGibbs PR #438](https://github.com/HajimeKawahara/exogibbs/pull/438)
proposes the normalized level potentials and a three-level dimer example.
The gas solver stays unchanged. The general GTH solver and the gas setup
adapter stay here. [The Japanese derivation and English translation](https://github.com/HajimeKawahara/doc_ExoGibbs/pull/21)
explain the Gibbs energy increase using KL divergence.

Compared [the proposal](https://github.com/HajimeKawahara/exogibbs/tree/f60924796830b83db2edc39706a520cb0a4c3812)
with [ExoDepot](https://github.com/HajimeKawahara/exodepot/tree/6cab7b8c1361437a4dda94a7206a5c46e95cc5d1/methods/lte_gibbs_gth)
at 1800, 2000, 2500 and 3500 K on CPU with JAX 0.10.0 in float64.
The three-state GTH fractions and the synthetic Na level potentials
agreed within 1e-12 relative, including their temperature derivatives.

The Na rates are illustrative. Before considering a public level solver,
try an independent multilevel dataset with consistent degeneracies,
partition coverage and collision rates. Compare the LTE limit and its
temperature derivative, then vary the radiation field at fixed abundance.
Keep the rate data and transfer model with the caller.
