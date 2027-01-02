# Differentiable GTH populations

How can a very weak level retain a meaningful derivative when transition
rates span many orders of magnitude? Grassmann–Taksar–Heyman elimination
combines positive terms. A custom JAX tangent rule reuses the pivot
factors in the forward solve and supports reverse differentiation.

For local statistical equilibrium, give `populations` a positive total
and a closed, irreducible matrix `R[from, to]` of nonnegative rates with
zero diagonal. Convert collision coefficients to rates per particle before
adding prescribed radiative rates. Use one time unit throughout. The
populations obey $\sum_j p_j R_{ji}=p_i\sum_j R_{ij}$ and sum to the
supplied total. Use 1 for fractions. Enable JAX x64.

```python
import jax
import jax.numpy as jnp
from methods.differentiable_gth.gth import populations

with jax.enable_x64():
    p = populations(jnp.array([[0., 2.], [3., 0.]]), 5.)  # [3., 2.]
```

Changing the time unit leaves the populations unchanged. For a path through
an eliminated level, divide the larger rate by the total exit rate when
scaling down and the smaller one when scaling up. This avoids a product
of two large or two tiny rates. Check for NaNs and test balance at your
rate scales. Exit sums, reciprocals and relative populations must still
fit in float64.

The [three-level example](uses/driven_levels.md) connects thermal rates
to a steady current and checks its effect on the populations.
For charge feedback see [hydrogen ionization](../ionization_equilibrium).
For rates that depend on the radiation from the gas see
[coupled NLTE](../nlte_shells).

Adapted with its tests from the MIT-licensed exojax-escape
[metal level solver](https://github.com/HajimeKawahara/exojax-escape/blob/d9cbb014d6724d45e74252bf6848c0e0ac586fc8/src/escape/metal_atom.py#L224).

Run the [example tests](test_gth.py) from the repository root with JAX, NumPy and pytest.

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/differentiable_gth/test_gth.py
```

[Scoped MCEG record](../../mceg/contracts/differentiable_gth.yaml)
