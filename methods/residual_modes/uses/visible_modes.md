# Can the largest residual mode disappear in disk integration?

Take two rings of eight equal-area pixels. Fit a mean and a cosine
amplitude on each ring using the [ring model](../../ring_product/) and
a global constant. The remaining patterns are `10 cos(2 phi)` and `sin(phi)`
with independent unit-variance amplitudes. Both rings stay visible.

Use [visibility moments](../../visible_modes/) to predict each mode's
variance over a rotation. Give each pixel weight 1/16. The factor two
counts both signs of frequency. Check against 32 direct views of the
known residual patterns.

```python
import numpy as np
from methods.residual_modes.residual_modes import residual_modes
from methods.ring_product.ring_product import RingProduct
from methods.visible_modes.visible_modes import visibility

ring = np.repeat([0, 1], 8)
phi = np.tile(np.arange(8)*np.pi/4, 2)
theta = np.arcsin([.25, .75])[ring]
inc = np.pi/6
_, jac = RingProduct(ring, np.cos(phi)[:, None]).evaluate(np.zeros(3))
waves = np.c_[10*np.cos(2*phi), np.sin(phi)]
root = waves + np.c_[np.cos(phi), ring]
u, var = residual_modes(np.c_[np.ones(16), jac], root)
np.testing.assert_allclose(var, [800., 8.])

ell = np.arange(32)[:, None]*np.pi/16
mu = np.cos(theta)*np.cos(inc) + np.sin(theta)*np.sin(inc)*np.cos(phi-ell)
assert mu.min() > 0
phase = np.exp(1j*phi[:, None]*np.arange(1, 3))
for p, limb in [(1, (0., 0.)), (2, (1., 0.))]:
    k = visibility(theta, inc, 2, limb)[:, 1:]
    z = (u*np.sqrt(var)).T @ (k*phase) / 16
    power = 2*np.sum(abs(z)**2, axis=1)
    direct = mu**p @ waves / 16
    np.testing.assert_allclose(power, direct.var(axis=0), atol=1e-15, rtol=0.)
```

The second harmonic carries 100/101 of the surface variance. Without
limb darkening the weight has only a constant and a first harmonic,
so the second harmonic contributes zero rotational variance (below
1e−30 numerically). The first contributes 1/128. With intensity
proportional to the viewing cosine, the projected weight becomes its
square and the second harmonic leads again (0.01907 versus 0.01277).
Check the geometry and limb law before truncating a map for prediction.

Synthetic check at [79a4392](https://github.com/HajimeKawahara/exodepot/tree/79a439283a6c1384dc9c09573d06ddf67fc202ce)
with Python 3.12.7 and NumPy 2.1.0 on CPU. Run from the repository root.
