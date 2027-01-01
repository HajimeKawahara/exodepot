# A fixed Gaussian instrument response for many spectra

When a fit changes the spectrum but holds the instrument and radial
velocity fixed, evaluate ExoJAX `ipgauss_sampling` on unit spectra once.
Row `i` of the resulting matrix is the sampled response to unit flux at
input `i`. For `n` input and `m` output wavenumbers, apply the same
`(n, m)` matrix to any array with wavenumber last.

Run from the exodepot root with JAX float64 enabled and
[ExoJAX](https://github.com/HajimeKawahara/exojax/tree/f034fc9024267261d75c6d11c503eafc3c9f0280).

```python
import numpy as np
from exojax.utils.constants import c
from methods.fixed_response.fixed_response import response_matrix

v = np.arange(-80, 80) * 0.5
nu = 2240 * np.exp(v / c)
kernel = np.arange(-16, 17) * 0.5
R = response_matrix(nu[40:120:4], nu, 1.5, 2.3, kernel)
spectra = np.array([np.ones_like(v), 1 - 0.7 * np.exp(-0.5 * (v / 2)**2)])
sampled = spectra @ R
np.testing.assert_allclose(sampled[0], 1., rtol=0, atol=2e-13)
```

- Use increasing log-spaced input wavenumbers in cm⁻¹. The output grid
  can run in either direction. Supply Gaussian standard deviation, RV and
  an odd, centered velocity grid in km/s. Match its spacing to `c Δlog ν`.
- ExoJAX interpolates at `ν_out (1 + RV/c)`. Pad the incident spectrum
  beyond these queries. FFT convolution assumes zero outside the grid.
  Edge attenuation is preserved. Check kernel extent and sampling separately.
- Build outside JIT and rebuild when either grid, RV, width or kernel changes.
  Gradients through the spectra remain available. Use direct evaluation
  to differentiate the response parameters.
- For [gray clouds](../gray_emission), use `weights @ (basis @ R)` when all
  columns share the response. For a photon-weighted ratio integrated over
  pixels, see [photon_weighted_response](../photon_weighted_response).
- Construction uses at most 64 unit spectra per batch. Storage is `8 n m`
  bytes. Compare setup cost and repeated evaluations on your own hardware.

Adapted from [DORAEX](https://github.com/HajimeKawahara/doraex) under the
[MIT license](../../LICENSE). The [numerical check](../../mceg/contracts/fixed_response.yaml)
uses NumPy, pytest and the sibling gray emission method.

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m pytest -q methods/fixed_response
```
