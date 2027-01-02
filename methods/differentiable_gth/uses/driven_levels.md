# Statistical equilibrium with a steady current

At 1000 K take a ground level and two excited sublevels of one term.
The statistical weights are [1, 1, 3] and the Boltzmann factors are
[1, 1/2, 1/4]. [Splitting](../../term_collision_rates/) an excitation
rate of 8 s⁻¹ gives upward rates 2 and 6 s⁻¹. Starting instead from
[downward rates](../../thermal_reverse/) of 4 and 8 s⁻¹ gives the same
matrix. Both constructions use ExoGibbs level potentials.

Add spontaneous decay from 2 to 1 at 4 s⁻¹. Scale only the collisions
by exp(u). With a = 4 exp(−u), balance requires
6 p₀ = (8 + a) p₂ and 4 p₁ = 2 p₀ + a p₂. Normalization gives
[8 + a, 4 + 2a, 6] / (18 + 3a). At u = 0 the cycle 0 → 2 → 1 → 0
carries 0.8 events per particle per second. Every level is stationary
even though individual pairs violate detailed balance.

Decay stays inside the excited term, yet its total fraction rises from
5/9 to 3/5. Level 1 returns to the ground at half the rate of level 2.

```python
import jax
import numpy as np
from methods.detailed_balance_sensitivity.paired import response
from methods.differentiable_gth.gth import populations
from methods.level_currents.currents import group_currents
from methods.term_collision_rates.rates import split_excitation
from methods.thermal_reverse.rates import collision_matrix

with jax.enable_x64():
    levels = (1000., 1000 * np.log([1., 2., 4.]), [1, 1, 3])
    c = split_excitation([[0, 8], [0, 0]], [0, 1, 1], *levels)
    down = [[0, 0, 0], [4, 0, 0], [8, 0, 0]]
    np.testing.assert_allclose(c, collision_matrix(down, *levels), rtol=1e-13)
    np.testing.assert_allclose(populations(c, 1.), np.array([4, 2, 3]) / 9, rtol=1e-13)

    decay = np.zeros((3, 3))
    decay[2, 1] = 4.
    p = populations(c + decay, 1.)
    dp = response(lambda r: populations(r + decay, 1.), c, [[(0, 1), (0, 2)]])
    np.testing.assert_allclose(p, [.4, .4, .2], rtol=1e-13)
    np.testing.assert_allclose(dp[:, 0], np.array([2, -8, 6]) / 75, rtol=1e-13)
    events = np.stack([c, decay]) * np.asarray(p)[:, None]
    net = group_currents(events, np.eye(3, dtype=bool))
    np.testing.assert_allclose(net, [[0, 0], [-.8, .8], [.8, -.8]], atol=1e-14, rtol=0)
```

Run from the root at [0f45416](https://github.com/HajimeKawahara/exodepot/tree/0f4541600535a3d424d3e700bbf8373059967d8d)
with [ExoGibbs](https://github.com/HajimeKawahara/exogibbs/tree/f839b668bf4bc00614a13ed17f2c871f98b47e51).
Checked on CPU with Python 3.12.2, JAX 0.10.0 and NumPy 2.1.0.
The synthetic rates test population balance and its sensitivity.
Real branching ratios and radiative feedback remain open.
