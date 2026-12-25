# Minimum-energy excitation of incident modes

A set of prescribed moments may admit many boundary fields. Selecting
individual eigenvectors can be discontinuous at a modal crossing. Instead,
let W map incident amplitudes to energy-weighted field samples, H map
them to boundary moments and y be the desired complex amplitudes. Solve
min ‖W f‖² with H f = y. The physical optimum is invariant to a change
of basis within the same incident subspace.

```python
import numpy as np
from incident import launch

# Two channels with energy costs 1 and 4 and a relative phase shift.
f = launch(np.diag([1., 2.]), [[1., 1j]], [1.])
np.testing.assert_allclose(f, [0.8, -0.2j])
```

For example, stack electric and magnetic samples of
[gyrotropic slab modes](../gyrotropic_slab) with the appropriate cell and
face weights. In Gaussian units weight these by √(Δx / 4π) and each
fluid velocity by √(ρ Δx) for a field plus particle energy metric up to
a common factor. Include any additional stored energy needed for the
medium. Choose velocity moments on the same incident fields. Apply
[interface scattering](../interior_modes) separately.

A prescribed incident field can differ from the total field at the
boundary in the presence of reflection. A positive energy metric alone
does not give the net power or specify a physical generator. Select
incoming branches independently. Check residuals and vary resolution
near degeneracies. Extremely uneven units may require rescaling.

Original implementation using NumPy and SciPy LAPACK ZGGLSE under the
repository license. Run `python -m pytest -q test_incident.py` here.
