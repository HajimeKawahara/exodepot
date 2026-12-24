# Stability of a traveling shear in reduced MHD

Estimate local exponential growth of perturbations of a sinusoidal
transverse flow and magnetic field. Both point along y. The guide
field points along z. A source maintains the carrier at fixed amplitude
and does not respond to perturbations. No density gradients or
compressibility enter. See the [Elsasser equations in Howes and
Nielson](https://arxiv.org/abs/1306.1455).

```python
import numpy as np
from sidebands import generator

m = generator(8, 0., .5, -.2, 1., 1., 2., -1.9+.1j, .04, .03)
growth = np.linalg.eigvals(m).real.max()
```

Use a real background √2 Re[U exp(iθ)] for a complex RMS amplitude,
θ = kx + lz − ωt. Supply kU, kB in inverse time, with B in velocity
units. Perpendicular diffusion rates include k² and the parallel
magnetic diffusion rate includes l². Project each perturbation onto
the in-plane unit vector (−β,α+j) normalized at each Fourier index j.
Its phase includes jθ plus the common spatial offset αkx + βky + δlz.
The generator retains advection by the opposite Elsasser field and
perturbations of that field acting on the carrier gradient.

Vary the three offsets, check the retained harmonic energy near the
truncation and increase n. Growth on this infinite uniform periodic
domain does not imply global instability of a finite traveling packet.
A nonpositive computed exponent cannot exclude transient growth or
modes outside the chosen truncation and offsets.

Original NumPy calculation under the repository license. Run
`python -m pytest -q test_sidebands.py` for a real-space check in
primitive variables, one-way waves and the steady shear limit.
