# Backlit rays with two Doppler shifts

What light is lost when foreground gas moves across a rotating source?
Interpolate the local stellar intensity and the foreground loss
separately, then multiply on each ray before summation.

    blocked[b, x] = sum_i w[i] I[b, T[i], mu[i], x - star[i]] L[i, b, x - gas[i]]

Intensity has axes (band, temperature, limb cosine, pixel). A foreground
loss might be 1 − exp(−τ), with axes (ray, band, pixel). Each ray can
already include multiple absorbing velocities. Supply visible rays only.
Use projected area weights. Evaluate additive emission separately.

```python
import numpy as np
from backlit import backlit_sum

spectrum = np.full((1, 1, 1, 7), 2.)
loss = np.ones((2, 1, 3))
out = backlit_sum(spectrum, [5000], [1.], loss, [.1, .2], [5000, 5000],
                  [1., 1.], [-2., -4.], [-1., 0.], start=-1., size=3, step=1.)
np.testing.assert_allclose(out, [[.2, .6, .6]])
```

All grids are uniform in increasing log wavelength. Coordinates are
in km/s of c Δln λ. Give each input's **first sample after shifting**
in the output frame, including any different padding offsets. Add a
positive displacement to move a spectrum redward. For a multiplicative
wavelength factor 1 + v/c, add c log1p(v/c). Supply one first sample
per ray, shared between bands. Local interpolation is linear in each
of temperature, limb cosine and log wavelength, including singleton
temperature or cosine axes. The foreground loss vanishes outside its
sample interval. Pad local intensities to cover the complete output.

Use float64 NumPy arrays. The Numba CPU kernel avoids storing the
shifted ray cube. It has no gradients and assumes a single wavelength
offset per ray for each component. Check edge behavior and convergence
in ray count and spectral spacing. Apply a detector response after the
sum. For one component per ray with ExoJAX sampling in wavenumber see
[ray_doppler](../ray_doppler).

Developed for exojax-escape, MIT license. Run with NumPy, Numba, SciPy
and pytest.

```sh
python -m pytest -q methods/backlit_rays/test_backlit.py
```

[Scoped evidence](../../mceg/contracts/backlit_rays.yaml)
