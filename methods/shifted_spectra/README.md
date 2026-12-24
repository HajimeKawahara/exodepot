# Continuous velocity search for signed spectral responses

How large can a detector statistic become under a common shift of several
spectral lines? On a log wavelength grid use the same velocity unit for
the samples, detector channels and shift limits. Positive shift moves a
feature to the right. For a nonnegative mixture with unit total weight
the largest single response is also the upper limit on the mixture.

```python
import numpy as np
from shifts import peak_response, shifted_spectra

x = np.arange(-80, 81)
f = np.exp(-0.5 * (x / 7)**2)
model = shifted_spectra(x, [f, f/2], [-9, 0, 9], [-40, 40])
peak, velocity = peak_response(model, [[1, -2, 1], [0, -1, 0]])
```

The last flux axis runs over an increasing grid. The result at one shift
has the same leading axes and one final axis for the supplied pixels.
Provide matching signed weights. The shifted channels must stay in the
input domain. Apply instrument and covariance operators beforehand or
pass their adjoint weights.

The search splits at every pixel minus spline knot and checks the knots
and stationary points of the weighted cubic. It uses SciPy's default
cubic spline. Overshoot, nearly coincident knots and cancellation can
affect the result. Verify with a refined grid. Use small windows because
the coefficient array scales with the number of distinct differences
times the number of output channels.

Developed for exojax-escape. MIT license. Requires NumPy and SciPy.
Run the synthetic checks from the repository root.

```sh
python -m pytest -q methods/shifted_spectra/test_shifts.py
```

[Scoped MCEG record](../../mceg/contracts/shifted_spectra.yaml)
