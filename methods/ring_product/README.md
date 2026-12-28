# A common longitude profile on latitude rings

Can the same curve describe a scalar field at different latitudes?
Fit a mean per ring and a rank-one variation $g_j L(\phi)$ with a
signed amplitude $g_j$ on ring $j$. The longitude profile is a linear
combination of supplied basis functions, typically sines and cosines.
The map and its Jacobian can enter a nonlinear forward model.

```python
import numpy as np
from ring_product import RingProduct

rings = np.repeat([0, 1], [8, 12])
phi = 2*np.pi*np.r_[np.arange(8)/8, np.arange(12)/12]
model = RingProduct(rings, np.c_[np.cos(phi), np.sin(phi)])
q = rings + (1-2*rings)*np.cos(phi-.3)
x = model.start(q, [np.cos(.3), np.sin(.3)])
field, jac = model.evaluate(x)
np.testing.assert_allclose(field, q-q.mean(), atol=1e-12)
```

Rows are equal-area pixels. The basis is centered on each sampled
ring, which allows irregular spacings. The first coordinates are
mean differences from the first sorted ring. One global constant is
removed. Next come all signed amplitudes and then the free profile
coefficients. The first coefficient is fixed at one. Its original
scale and sign are absorbed by the amplitudes. Near a zero first
coefficient, move a better constrained basis column to the front.
Check rank and sampling before interpreting any recovered parameters.
The curve is unconstrained at zero amplitude on all rings. A full-rank
initial linear fit does not guarantee identifiable profile parameters.

Run `python -m pytest -q methods/ring_product` with NumPy. The checks
cover exact recovery up to the global mean, analytic derivatives and
invalid initializations. See the [numerical record](../../mceg/contracts/ring_product.yaml).
