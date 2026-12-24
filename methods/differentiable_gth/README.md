# Differentiable GTH populations

How can a very weak level retain a meaningful derivative when transition
rates span many orders of magnitude? Grassmann–Taksar–Heyman elimination
combines positive terms. A custom JAX tangent rule reuses the pivot
factors in the forward solve and supports reverse differentiation.

Give `populations` an irreducible matrix `R[from, to]` of nonnegative
rates with zero diagonal and a positive total density. The returned
densities obey $\sum_j p_j R_{ji}=p_i\sum_j R_{ij}$ and sum to that total.
Enable JAX x64. Check for NaNs and test the balance at your rate scales.

```python
import jax
import jax.numpy as jnp
from methods.differentiable_gth.gth import populations

with jax.enable_x64():
    p = populations(jnp.array([[0., 2.], [3., 0.]]), 5.)  # [3., 2.]
```

This is a closed network. For continuum exchange with charge balance,
see [ionization equilibrium](../ionization_equilibrium).
Adapted with its tests from the MIT-licensed exojax-escape
[metal level solver](https://github.com/HajimeKawahara/exojax-escape/blob/d9cbb014d6724d45e74252bf6848c0e0ac586fc8/src/escape/metal_atom.py#L224).

Run the [example tests](test_gth.py) from the repository root with JAX, NumPy and pytest.

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/differentiable_gth/test_gth.py
```

[Scoped MCEG record](../../mceg/contracts/differentiable_gth.yaml)
