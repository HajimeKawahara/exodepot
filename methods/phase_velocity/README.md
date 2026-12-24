# Velocity distribution over an oscillation

Use a spectral velocity kernel when an exposure averages a periodic
motion. For uniform phase φ and maximum speed V, take the projected
velocity V tanh(b sin φ) / tanh(b). The limit at b = 0 gives a sinusoid.
Increasing b concentrates time at both extrema. The two rows integrate
the negative and positive half cycles separately so their light can be
weighted independently.

```python
import numpy as np
from phases import phase_velocity

edges = np.linspace(-2., 2., 81)
blue, red = phase_velocity(edges, 1.5, 2.)
kernel = .4 * blue + .6 * red
```

Use the same units for edges and speed. This implementation maps edges
to sine coordinates then calls ExoJAX integrated_rotkernel_trans. It
returns JAX bin masses with shape (..., 2, bins). It uses NumPy for the
inverse map, so pass concrete inputs. Keep edges beyond the extrema,
enable 64-bit arithmetic and refine the sampling when convolving steep
features. Very steep waveforms can round to their terminal speed in
finite precision. Each half assumes constant intrinsic intensity.

Run `JAX_ENABLE_X64=1 python -m pytest -q methods/phase_velocity/test_phases.py`
with NumPy, JAX, ExoJAX and pytest. The [record](../../mceg/contracts/phase_velocity.yaml)
compares the kernel with analytic bins and direct phase histograms.
