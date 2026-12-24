# When does a stationary population derivative predict a time response?

Consider two levels with unit total population. Collision rates are
2 upward and 5 downward per second, with an additional spontaneous loss
of 3 per second. Scale both collision rates by exp(u), preserving
[detailed balance](../../detailed_balance_sensitivity/) for that pair.
The [steady solution](../../differentiable_gth/) at u = 0 has upper
fraction 0.2. A small change in u therefore drives the upper fraction
at 2 × 0.8 − 5 × 0.2 = 0.6 per second.

Replace the redundant first rate equation with conservation of the total
perturbation. This algebraic row has zero capacity. The second row
describes the actual kinetics of the upper level. With exp(−iωt), its
response to a unit log-rate perturbation is 0.6 / (10 − iω).

```python
import jax
import jax.numpy as jnp
import numpy as np
from methods.differentiable_gth.gth import populations
from methods.detailed_balance_sensitivity.paired import response as static
from methods.harmonic_response.periodic import response

jax.config.update("jax_enable_x64", True)
collisions = jnp.array([[0., 2.], [5., 0.]])
radiation = jnp.array([[0., 0.], [3., 0.]])


def steady(r):
    return populations(r + radiation, 1.)


p = steady(collisions)
slope = static(steady, collisions, [[(0, 1)]])[:, 0]
w = np.array([0., 1., 10., 100.])
drive = 2*p[0] - 5*p[1]
f = np.broadcast_to([[0.], [drive]], (len(w), 2, 1))
x, error = response([[1., 1.], [2., -8.]], np.diag([0., 1.]), w, f)
np.testing.assert_allclose(x[0, :, 0], slope, atol=1e-13, rtol=0)
np.testing.assert_allclose(x[:, 1, 0], .6 / (10 - 1j*w), atol=1e-13, rtol=0)
np.testing.assert_allclose(x.sum(axis=1), 0., atol=1e-13)
assert max(error[:, 0]) < 1e-13
```

At zero frequency the two solvers give the same derivative, 0.06.
At 10 rad/s the upper response is 0.03 + 0.03i. The smaller amplitude
and phase lag matter even though the total population stays fixed.
A time-dependent radiation field would require more equations.

Checked on CPU at [52f3697](https://github.com/HajimeKawahara/exodepot/tree/52f3697e988563ad5d4b5ead8450f000a224b3a8)
with Python 3.12.2, JAX 0.10.0, NumPy 2.1.0 and SciPy 1.17.1.
Run from the repository root.
