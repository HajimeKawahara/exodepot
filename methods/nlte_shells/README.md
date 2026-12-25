# Coupled shell NLTE

In non-LTE a photon changes the population that determines how far the
next photon travels. Recomputing radiation at each proposed population
makes the radiation field and statistical equilibrium consistent.

1. Supply a positive `initial[shell, level]`. Row sums fix total densities.
2. Given a trial population, `rates(p)` must recompute radiation and
   return a closed rate matrix `[shell, from, to]` for every shell.
3. [GTH](../differentiable_gth) gives a target population for each matrix.
   Damped Newton steps bring trial and target log population ratios
   together. `residual` is their maximum absolute difference.

For a runnable example, `model` in [test_nlte.py](test_nlte.py) combines
[two-way shell transport](../spherical_shell_transfer) with `two_level_rates`.
At one frequency in photon occupation units, $J$ drives excitation
$gJ$ and de-excitation $1+J$ in units of spontaneous decay. The opacity
is proportional to $g n_l-n_u$ and the emission to $n_u$.
The test illuminates just one boundary and differentiates the resulting
populations with respect to its brightness.

```python
import jax
import jax.numpy as jnp
from methods.nlte_shells.nlte import solve_nlte
from methods.nlte_shells.test_nlte import model

with jax.enable_x64():
    result = solve_nlte(model(0.8, 0.0), jnp.ones((2, 2)))
    assert result.converged
    print(result.population, result.residual)
```

The upper populations were 0.573893 and 0.610727 on the reference CPU
run. The maximum log-ratio residual was about $1.66 \times 10^{-11}$.

Use small grids with every shell sampled. The Jacobian is dense.
A failed solve returns NaN populations. Implicit derivatives require
a nonsingular root. Supply new physics for ionization or energy balance.
This compact example grew out of the exojax-escape Hα experiments and
[coupled hydrogen solver](https://github.com/HajimeKawahara/exojax-escape/blob/dee807a78d22eb4cf6b4f583747ae4adb3c4a717/src/escape/coupled_hydrogen.py).

Run the [example tests](test_nlte.py) from the repository root in the
[shell transfer environment](../spherical_shell_transfer/README.md#reproduce-the-blue-ray).

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/nlte_shells/test_nlte.py
```

[Scoped MCEG record](../../mceg/contracts/nlte_shells.yaml)
