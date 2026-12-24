# Checking Maxwellian weights with shell transfer

The first [Cleanup](../../../README.md#cleanup) compared two exponential
integrals at exodepot revision `052a759fc2df819f53e673ea802dc77a8c4ca8ae`.
Use a unit path, no emission and unit intensity at both boundaries in
[shell transfer](../../spherical_shell_transfer/). Its mean intensity β and
local response γ integrate 1 and 1−u against exp(−du) over 0 ≤ u ≤ 1,
where d is optical depth. Set d = ΔE/(kT) instead. The weights on the
two endpoints of Eσ in a [collision rate](../) are then dγ and d(β−γ)
after removing the common thermal speed, exp(−E₀/kT) and 1/(kT).
These also weight a source linear in optical depth measured from the exit.

Run from the root with `JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python`.
Choose kT = 1 eV and E₀ = 1 eV. Excite each endpoint separately.

```python
import numpy as np
import jax.numpy as jnp
from methods.maxwellian_collision_rates.maxwell import rate_coefficient
from methods.spherical_shell_transfer.spherical import (
    spherical_shell_paths, spherical_shell_transfer,
)

d = (1 + 10.**np.linspace(-12, 1.8, 47)) - 1  # actual floating point widths
paths = spherical_shell_paths(jnp.array([2., 1.]), jnp.zeros(1))
one = jnp.ones((1, d.size))
f = spherical_shell_transfer(paths, d*one, 0*one, one, one, jnp.ones(1))
beta, gamma = np.array([f.mean_intensity[0], f.local_response[0]])
shell = np.array([d*gamma, d*(beta-gamma)])

kt, mass = 1.602176634e-19, 9.10938e-31
speed = 100*np.sqrt(8*kt/(np.pi*mass))
rate = np.array([[rate_coefficient([1., 1.+h], s/[1., 1.+h], kt/1.380649e-23, mass)
                  for h in d] for s in np.eye(2)]) * np.e/speed
x, w = np.polynomial.legendre.leggauss(64)
u = (x+1)/2
ref = (np.array([1-u, u])*(w/2)) @ (d*np.exp(-u[:, None]*d))
for result in (shell, rate):
    np.testing.assert_allclose(result, ref, rtol=1e-12, atol=0)
```

Relative errors against Gauss–Legendre quadrature stayed below 1.6e-14
for the shell and 7.0e-14 for the rate (CPU float64,
NumPy 2.1.0, JAX 0.10.0). Directly subtracting β from one lost precision
on narrow intervals, reaching 5.3e-9. At very large d, β−γ can also lose
precision. Keep the independent series and backends. This checks the
interval weights only, leaving energy coverage and ray sampling open.
