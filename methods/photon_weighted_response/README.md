# Photon-weighted transit depths through a finite pixel

How does an unresolved stellar line change the apparent transit depth?
Cache a linear response for many depth spectra with fixed illumination,
Doppler velocities, Gaussian line spread functions and pixel quadrature.
Use a recent [ExoJAX](https://github.com/HajimeKawahara/exojax/tree/ba07a0c0f1d2ec1ecbdb29c55272c085520af9c6)
with `ipgauss_variable_sampling`, JAX in float64 mode, NumPy and SciPy.

```python
import numpy as np
from exojax.utils.constants import c
from photon_response import response

x = np.linspace(-70, 70, 281)  # km/s
nu = 2240 * np.exp(x/c)
z, quad = np.polynomial.legendre.leggauss(5)
nodes = 2240 * np.exp((np.array([-8, 0, 8])[:, None] + 1.5*z)/c)
rv = np.array([-4., 6.])
photons = 1 - 0.89*np.exp(-0.5*((x-rv[:, None])/2.3)**2)
op = response(nu, nodes, quad, [2., 3., 4.], rv, [0.4, 0.6], photons)
depth = 0.01 + 0.003*np.exp(-0.5*(x/1.7)**2)
print(op.sample(depth))                 # JAX, incident grid last
h = op.matrix().T @ [1., -2., 1.]       # signed incident weights
print(h @ depth)
```

Each exposure has incident photon counts `F` per log wavenumber interval
and a response `R`. For a common fractional depth `d`, the observed depth
in a pixel is `Σ t R(F d) / Σ t R(F)`. Sum counts over exposures before
dividing. The derivative of the linear ExoJAX response with respect to
flux supplies each kernel. Multiply by the incident photons, accumulate
with time weights `t`, and normalize each row. Rebuild when these inputs
change. The returned SciPy CSR matrix and JAX sampler share the same rows.

- Use increasing, evenly log-spaced input wavenumbers in cm⁻¹. Supply
  `nodes[pixel, node]` in cm⁻¹ with common nonnegative quadrature weights.
  Map the nodes and weights from the desired detector integration variable.
- Supply Gaussian standard deviations per pixel and one RV per exposure
  in km/s. Positive RV moves a fixed output kernel to higher input
  wavenumber. Provide `photons[exposure, grid]` in the depth grid frame
  with the appropriate stellar shifts already applied.
- Each exposure weight is nonnegative. Every pixel needs positive total
  counts. The grid must cover all shifted nodes out to `extent` standard
  deviations (default 8). Refine the grid, quadrature and extent together,
  especially across dark lines. A support check cannot establish adequate
  sampling. Reduce `batch` to limit intermediate arrays.

The transpose can supply input weights to
[paired line bounds](../paired_line_bounds) for compatible mixing models.

Adapted from transmission spectroscopy work in
[exojax-examples](https://github.com/HajimeKawahara/exojax-examples).
[MIT license](../../LICENSE). Run from the ExoDepot root.

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m pytest -q methods/photon_weighted_response/test_photon_response.py
```

[Scoped MCEG record](../../mceg/contracts/photon_weighted_response.yaml)
