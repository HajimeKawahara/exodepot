# Specific intensity from outgoing flux quadrature

Preserve the separate ray contributions of a thermal spectrum before
adding them. Fit a quadratic in the outgoing cosine, weighted by projected
area. This is the linear, unnormalized form of a quadratic limb-darkening
fit. Evaluate at each visible surface element to keep wavelength-dependent
limb darkening through a later Doppler sum.

```python
import numpy as np
from flux_rays import quadratic_ray_weights

x, w = np.polynomial.legendre.leggauss(4)
mu, w = (x+1)/2, w/2
contributions = 2*mu*w * (1 + mu)
intensity = quadratic_ray_weights(mu, w, [.1, .7]) @ contributions
np.testing.assert_allclose(intensity, [1.1, 1.7])
```

The first axis holds contributions 2 μ w I. If I includes a factor of π,
so does the result. Use positive weights for integration over [0,1].
The constant term in the fit preserves the original quadrature sum on the
same nodes, even for nonquadratic angular spectra. A separate projected
area factor is still needed for disk integration. Do not apply a second
limb law. Fits are unconstrained and can extrapolate to negative intensities
near the limb. Check the range and compare to additional rays.

Original NumPy implementation under the repository MIT license. Related
[ExoJAX coefficient fit](https://github.com/HajimeKawahara/exojax/blob/37e13c7f28a9d348e19cc3f1e6b38534ed1e4440/src/exojax/postproc/limb_darkening.py).
Run `python -m pytest -q methods/flux_rays` from the repository root.
