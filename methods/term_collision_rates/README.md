# Split LS term excitation rates into fine structure

How can a thermal rate table for unresolved atomic terms supply rates for
a statistical equilibrium solver with several J sublevels per term?

```python
import numpy as np
from methods.term_collision_rates.rates import split_excitation

q = [[0, 8], [0, 0]]
rates = split_excitation(q, [0, 1, 1], 500., [0, 800, 805], [1, 1, 3])
np.testing.assert_allclose(rates[0], [0, 2, 6])
```

Supply excitation coefficients in any consistent units. The last two axes
index initial and final terms. Only the strict upper triangle can be
nonzero. Give level energies divided by Boltzmann's constant in K, weights
and consecutive term indices starting at zero in level energy order.
The leading axes of the input and temperature must broadcast.

Assume every sublevel of the initial term has the same total excitation
rate to the final term. Split it in proportion to the final statistical
weights. The sum over destinations recovers the input for **each** source.
For the reverse use the difference of
[ExoGibbs level potentials](https://github.com/HajimeKawahara/exogibbs/blob/f839b668bf4bc00614a13ed17f2c871f98b47e51/src/exogibbs/thermo/levels.py)
at each actual level energy. The shared [reverse rate](../thermal_reverse)
also handles input de-excitation rates. Missing pairs and within-term
rates give zero. Use a separate [coverage mask](../collision_coverage)
to merge with existing data. Replace both directions together.

This statistical prescription does not calculate angular momentum
recoupling. Interleaved terms, nonthermal colliders and competing fine
structure prescriptions require separate treatments. See the discussion
of LS rates in [Barklem (2007)](https://arxiv.org/abs/astro-ph/0609684).
Check for NaN on invalid values or reverse overflow. Use JAX float64 for
large energy gaps. No tables are bundled.

Developed for exojax-escape under the MIT license. Run from the repository
root with NumPy, JAX, the linked ExoGibbs version and pytest.

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/term_collision_rates/test_rates.py
```

[Scoped MCEG record](../../mceg/contracts/term_collision_rates.yaml)
