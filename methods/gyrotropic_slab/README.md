# Axial modes of a gyrotropic slab

Compute monochromatic electromagnetic modes in a stratified medium with
a local anisotropic dielectric tensor. Material and fields depend on
depth x and longitudinal coordinate z. Assume time and axial dependence
exp(i k z − i ω t) and no y dependence. The symmetry axis is z. Use
positive frequency, unit relative permeability and a common field unit
for E and B (in SI, supply E and interpret the magnetic output as cB).

Pass one width ω Δx/c per cell. The three relative permittivities act on
Ex + i Ey, Ex − i Ey and Ez respectively. They can come from a local
conductivity via ε = 1 + 4π i σ/ω in Gaussian units. See the
[circular representation](https://farside.ph.utexas.edu/teaching/plasma/Plasma/node64.html).
There is no material model here. Use passive inputs and prescribed
planes with Ez = Bz = 0 at both x boundaries. Those planes carry no
normal power. A vacuum exterior needs its own boundary treatment.

```python
import numpy as np
from slab_modes import modes

r = modes([.3, .4], [2., 2.], [2., 2.], [2., 2.])
assert np.count_nonzero(np.isclose(r.index, np.sqrt(2.))) == 2
```

With x measured in c/ω and D the electric displacement, eliminate the
longitudinal fields to obtain

    (kc/ω)² Ex = Dx + ∂x [(1/εz) ∂x Dx]
    (kc/ω)² Ey = Dy + ∂x² Ey.

The finite-volume gradients use two half cells in series. Ey and By are
continuous at material interfaces. So are the tangential Ez and Bz
recovered on faces. Other components and D are cell centered. The index
is kc/ω. Use the sign with axial decay and check forward energy transport
for lossless propagating modes. Each column has arbitrary phase and
normalization. Check convergence by refining layers and comparing
subspaces in near degeneracies. Reject ill-conditioned results near
poles or cutoffs. Floating point error can dominate weak damping.

Check the identity between twice the imaginary part of the index times
the integrated axial flux and integrated dielectric loss in the tests.
Split the axial electric loss into two half cells at each interface.
Original finite-volume implementation under the repository license.
Run `python -m pytest -q test_slab_modes.py` here with NumPy installed.
