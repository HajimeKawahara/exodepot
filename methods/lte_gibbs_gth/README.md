# Gibbs minimization and GTH in the LTE limit

Can a statistical equilibrium solver recover the same level populations
as a thermochemical equilibrium solver? [Split](levels.py) one ideal-gas
species into internal levels and minimize Gibbs energy again. Independently,
give the original species total and a transition matrix to the
[Grassmann–Taksar–Heyman (GTH) solver](../differentiable_gth/).
Compare the level amounts **and their sum**.

## Why the answers agree

Write $h_s=\mu_s^\circ/(RT)$ for the parent species. Give each level its
own copy of the parent's elemental and charge column. For statistical
weights $g_i>0$, energies $\theta_i=E_i/k_B$ in K and $T>0$, use

$$
\pi_i=\frac{g_i e^{-\theta_i/T}}{\sum_j g_j e^{-\theta_j/T}},
\qquad h_i=h_s-\ln\pi_i.
$$

For a fixed parent amount $N$ in mol and level fractions $f_i$, ideal
mixing changes the Gibbs energy by

$$
G_{\rm split}-G_{\rm original}
= NRT\sum_i f_i\ln(f_i/\pi_i)\ \geq\ 0.
$$

Its minimum is zero at $f=\pi$. Thus minimizing over the levels leaves
the original chemical equilibrium intact. On the kinetic side, pairwise
detailed balance $\pi_i R_{ij}=\pi_j R_{ji}$ makes $\pi$ stationary.
A closed, irreducible network has a unique stationary distribution.
Given the original species mole fraction $x_s>0$, GTH therefore returns
the same $x_i=x_s\pi_i$ as the expanded Gibbs solve. If detailed balance
holds over a temperature interval, differentiate **both** $x_s$ and
$\pi_i$ at fixed pressure and elemental totals to compare slopes.

## Try two synthetic levels

`split_levels` uses [ExoGibbs level potentials](https://github.com/HajimeKawahara/exogibbs/blob/f839b668bf4bc00614a13ed17f2c871f98b47e51/src/exogibbs/thermo/levels.py).
Use the tested revision below or a later version that includes this function.
Run from the repository root in an isolated Python 3.12 environment.

```sh
python -m pip install pytest "exogibbs @ git+https://github.com/HajimeKawahara/exogibbs.git@f839b668bf4bc00614a13ed17f2c871f98b47e51"
JAX_PLATFORMS=cpu python -m pytest -q -s methods/lte_gibbs_gth/test_levels.py
```

All three tests should pass. The example uses the neutral Na abundance
at 2500 K and 1 bar.
Its level gap and rates are synthetic. The downward rate sets the time
unit and detailed balance sets the upward rate.

```python
import jax
import jax.numpy as jnp
from exogibbs.api.gas import EquilibriumOptions, solve
from exogibbs.presets.curated import chemsetup
from methods.differentiable_gth.gth import populations
from methods.lte_gibbs_gth.levels import split_levels

with jax.enable_x64():
    gas = chemsetup()
    k = gas.species.index("Na1")
    levels = split_levels(gas, "Na1", [0., 5000.], [1., 2.])
    args = dict(T=2500., P=1., b=gas.element_vector_reference,
                options=EquilibriumOptions(epsilon_crit=1e-13), return_diagnostics=True)
    parent, a = solve(gas, **args)
    resolved, b = solve(levels, **args)
    assert a["converged"] and b["converged"]
    rates = jnp.array([[0., 2 * jnp.exp(-5000. / 2500.)], [1., 0.]])
    print(resolved.x[k:k+2])
    print(populations(rates, parent.x[k]))
```

Both give mole fractions near [2.15158e−6, 5.82369e−7]. The input order
sets the level order. Rates run from row to column with zero diagonal.
The comparison uses the same normalization throughout. To get number
densities, supply the species number density as the GTH total instead.

## What can go wrong

- **Counting the partition function twice.** In the [dimer test](test_levels.py)
  at 2000 K and 1 bar, $x_{A_2}=e^{6000/T}x_A^2$ and $x_A+x_{A_2}=1$.
  Omitting the normalization in $\pi_i$ preserves all three level ratios
  but shifts $x_A$ from 0.199621 to 0.468771.
- **Breaking detailed balance.** With thermal collisions and spontaneous
  decay, removing the Planck radiation field lowers the upper fraction
  within Na from 21.30% to 11.92% at 2500 K. Only GTH sees the changed rates.
- **Trace species.** At 3500 K, merging the Na levels recovered the 537
  original mole fractions within 5e−16 in absolute terms on the tested CPU.
  A uniform relative tolerance of 1e−10 failed. The largest relative
  difference was 2.64e−8 for F10S2 at a mole fraction around 1.2e−134.

Use a complete or explicitly normalized model of the parent levels.
A truncated list assigns the entire parent abundance to the retained
levels. The split preserves the parent's thermochemistry by construction.
It supplies no absolute rates, ionization feedback or radiation transport.
See the [numerical record](../../mceg/contracts/lte_gibbs_gth.yaml) and
the [ExoGibbs distillation and comparison](uses/distillation.md).
