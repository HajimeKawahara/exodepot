# Circular harmonics of transverse waves

Separate two real periodic components into circular modes before applying
different complex responses to each handedness and harmonic. Examples
include differential phase delay or damping in a birefringent medium.

```python
import numpy as np
from circular import analyze, synthesize

phase = np.arange(15)*2*np.pi/15
mean, z = analyze([np.cos(phase), np.sin(phase)])
np.testing.assert_allclose(abs(z[0, 0]), 1.)
wave = synthesize(mean, z * np.array([[0.8], [0.3]]))
```

Input phase increases as 2πj/N without repeating the endpoint. With
positive harmonic m represented by exp(i m φ), let X and Y be the forward
FFT coefficients divided by N. The two rows are X + iY and X − iY.
The squared modulus summed over both rows and all harmonics equals the
sum of the two component variances. The constant term stays in Cartesian
coordinates. To propagate at fixed time for φ = −ωt, for example, multiply
each circular coefficient by exp(i k d) with its own complex wavenumber.

Odd input length avoids a separate real Nyquist mode. Resolve the waveform
before analysis. Oversampling reconstructs the same trigonometric polynomial.
The user supplies the response and checks its sign, units and physical model.

Requires NumPy and pytest. Run `python -m pytest -q methods/circular_harmonics`.
See the [numerical record](../../mceg/contracts/circular_harmonics.yaml).
