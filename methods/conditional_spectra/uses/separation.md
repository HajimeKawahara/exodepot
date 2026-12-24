# Which spectral differences survive binning?

With all native pixels available, [separation](../../spectral_separation/)
independent of exact bin means B y requires weights w with wᵀ C Bᵀ = 0
under Gaussian noise C. Use C Bᵀ as the nuisance design. Whitening with
C = L Lᵀ turns its columns into Lᵀ Bᵀ, the very space removed by
[conditioning](../). For two fixed models the best direction is therefore
the [matched filter](../../contrast_update/) on their remaining contrasts.

The first [Cleanup](../../../README.md#cleanup) tested revision
`052a759fc2df819f53e673ea802dc77a8c4ca8ae` with NumPy 2.1.0 and
SciPy 1.17.1. Run from the root. The third bin repeats the first.

```python
import numpy as np
from methods.conditional_spectra.conditional import Conditional
from methods.contrast_update.contrasts import directions
from methods.spectral_separation.separation import separate

C = .4**abs(np.subtract.outer(np.arange(5), np.arange(5)))
B = .5*np.array([[1, 1, 0, 0, 0], [0, 0, 0, 1, 1], [1, 1, 0, 0, 0]])
delta = np.array([2., 1., 4., 1., 2.])
T = Conditional(C, B).T
fit = separate(delta[:, None], np.zeros((5, 1)), C, nuisance=C @ B.T)
np.testing.assert_allclose(fit.weights, directions(T, [delta])[0], atol=1e-12, rtol=0)
np.testing.assert_allclose(fit.gap, np.linalg.norm(T @ delta), atol=1e-12, rtol=0)
partial = Conditional(C, B, mask=np.array([True, True, False, True, True])).T
assert np.linalg.norm(partial @ delta) < fit.gap
```

The full filter weights agreed within 5e-16. Hiding the center pixel
reduced the gap from 4.144 to 1.428 reference standard deviations.
For a partial mask, use the actual conditional T. For example, separate
the two families in T coordinates with identity noise and map a resulting
weight vector back with Tᵀ. Check that some contrasts survive first.
