# Can a flux fit hide negative intensity?

Place a cool gray layer of depth 4 over a warmer gas layer of depth 1.
Use sources $10^{-4}$ and 1 in the same units of $\pi I$, with no incident
light below. Keep the four [gray emission](../../gray_emission/) rays
separate by summing only over the three boundaries of each ray.

```python
import jax
import numpy as np
from methods.gray_emission.gray import gas_basis, gray_weights
from methods.flux_rays.flux_rays import linear_ray_weights, quadratic_ray_weights

x, w = np.polynomial.legendre.leggauss(4)
mu, w = (x+1)/2, w/2
with jax.enable_x64():
    b = gas_basis([[1e-4], [1.]], [[0.], [1.]], mu, w, cloud_top=True)
    a = gray_weights([[4., 0.]], mu, cloud_top=True)
    rays = np.asarray((a.reshape(4, 3) * b.reshape(4, 3)).sum(axis=1))

def exact(u):
    return 1e-4 * (1 - np.exp(-4/u)) + np.exp(-4/u) * (1 - np.exp(-1/u))

np.testing.assert_allclose(rays, 2*mu*w*exact(mu), rtol=1e-14)
fit = quadratic_ray_weights(mu, w, mu) @ rays
np.testing.assert_allclose((2*mu*w) @ fit, rays.sum(), rtol=1e-14)
assert quadratic_ray_weights(mu, w, .4) @ rays < 0 < exact(.4)
assert linear_ray_weights(mu, w, .4) @ rays > 3 * exact(.4)
```

The quadratic fit preserves the quadrature sum but gives −0.0003892 at
$\mu=0.4$. Linear interpolation gives 0.0005116. The two-layer solution
gives 0.0001417. Positivity alone leaves a large error between nodes.
Check angular resolution before shifting these rays in velocity.

Synthetic check at [0d9d9a3](https://github.com/HajimeKawahara/exodepot/tree/0d9d9a3eeb49c56fbc55f86c9c033b0b33c9286d)
with Python 3.12.7, NumPy 2.1.0 and JAX 0.10.0 on CPU. Run from the root.
