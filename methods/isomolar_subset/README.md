# Equilibrate a subset of an ideal gas after quenching

Can CO, CO₂, H₂ and H₂O keep reacting after other gases freeze?
Use the original ExoGibbs formula matrix, thermochemical functions and
equilibrium solver on the active species. Keep the other molecules
fixed. This helper checks when the ideal mixing term from those
spectators cancels exactly. It implements no thermochemical solver.

From the repository root with ExoGibbs and JAX in double precision

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from exogibbs.presets.fastchem import chemsetup
from exogibbs.api.equilibrium import equilibrium
from methods.isomolar_subset.subset import isomolar_subset

gas = chemsetup(silent=True)
sub = isomolar_subset(gas, ("C1O1", "C1O2", "H2", "H2O1"))
n = jnp.array([0.020, 0.002, 0.740, 0.015])
b = sub.formula_matrix @ n
q, info = equilibrium(sub, 900., 1., b, return_diagnostics=True)
assert info["converged"]
assert abs(q.n.sum() - n.sum()) < 1.e-8
assert jnp.max(abs(sub.formula_matrix @ q.n - b)) < 1.e-8
```

Temperature is in kelvin, pressure in bar. Use **q.n** in the original
extensive units. The example starts with amounts per molecule of the
whole atmosphere. The remaining 0.223 stays frozen. The field q.x
is normalized on the active subset alone.

For active formula matrix A every allowed reaction vector v satisfies
A v = 0. Require the row of ones to belong to the row space of A.
Then sum(v) = 0 and inserting a fixed spectator population shifts
all dimensionless chemical potentials by the same constant. The
reaction affinities are unchanged. The same cancellation gives
pressure independence. Dissociation such as A₂ → 2 A breaks this
argument. The helper rejects such a network.

Use neutral gas species, small integer atom counts (up to 100),
independent nonzero element rows and at least one free reaction.
Rank is numerical. Avoid ill-conditioned formula matrices. Check
thermochemical validity, convergence and conservation for each use.
This calculation assumes complete equilibration among the selected
species. The choice of those species and of a second quench
temperature requires physical justification. See
[Tsai et al. (2018)](https://doi.org/10.3847/1538-4357/aac834)
for the CO₂ motivation. No rate, timescale or pressure level follows
from this construction.

Run `python -m pytest -q methods/isomolar_subset/test_subset.py`.
Original adapter under the repository MIT license.
[Scoped evidence](../../mceg/contracts/isomolar_subset.yaml)
