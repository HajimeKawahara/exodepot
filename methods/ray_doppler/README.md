# Sum spectra over rays with different Doppler shifts

Each ray has its own emergent spectrum and weight. Evaluate several
velocity fields on those rays without building an array indexed by field,
ray and pixel. Use a uniform log wavelength grid increasing to the red.
The grid spacing and shifts are in km/s, measured as $c\,\Delta\ln\lambda$.

```python
import numpy as np
from methods.ray_doppler.shifts import ray_sum

rays = np.zeros((2, 9))
rays[:, 4] = 1
fields = [[2, -2], [0, 0]]
total = ray_sum(rays, [2, 3], fields, step=1.)
np.testing.assert_allclose(total[0, [2, 6]], [3, 2])
np.testing.assert_allclose(total[1, 4], 5.)
```

Give one weight per ray. No normalization is applied. Optional band axes
go between ray and pixel. A positive velocity shifts the spectrum to the
right. Each velocity is constant over its ray and acts on every band.
Resolve velocity gradients inside the transfer calculation separately.

[ExoJAX sampling](https://github.com/HajimeKawahara/exojax/blob/f034fc9024267261d75c6d11c503eafc3c9f0280/src/exojax/postproc/response.py)
on an index ramp gives one fractional offset per field and ray. Ratios
of successive wavenumbers are constant, so a Numba CPU loop can reuse
these offsets. The output is a float64 NumPy array without gradients.
Endpoints continue as constants. Pad spectra before shifting and check
the spacing against a direct evaluation on the target grid.

Developed for exojax-escape under the MIT license. Run with NumPy, JAX,
Numba, ExoJAX and pytest from the repository root.

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/ray_doppler/test_ray_doppler.py
```

[Scoped MCEG record](../../mceg/contracts/ray_doppler.yaml)
