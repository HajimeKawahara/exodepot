# Harmonic response of a linearized rate system

Solve periodic energy, population or transport perturbations at many angular
frequencies. A single complex generalized Schur decomposition reduces each
shifted system to triangular form. This also allows instantaneous balance
equations with zero capacity. Use NumPy and SciPy.

```python
import numpy as np
from periodic import response

w = np.array([0., 1., 3.])
f = np.ones((3, 1, 1))
x, error = response([[-2.]], [[5.]], w, f)
np.testing.assert_allclose(x[:, 0, 0], 1 / (2 - 5j*w))
assert error.max() < 1e-13
```

Linearize C dx/dt = J x + f once. The driver and solution use
exp(−iωt), with the same amplitude convention. Use radians per time and
compatible units in each equation. Supply a forcing column for each case
at each frequency, including any desired static component at zero.
Compute the defect per column against the original matrices.

Require a unique particular solution at every requested frequency.
Near resonance, poor scaling and nonnormal growth can produce large forward
errors even with a small defect. The diagonal check catches some singular
shifts and can reject highly disparate equation scales. Scale the equations and check sensitivity separately. A periodic
particular solution gives no stability guarantee. Coefficients must remain
fixed over a cycle. The method uses dense matrices.

The [two-level example](uses/populations.md) compares the zero-frequency
limit to a differentiated stationary population and checks the phase lag.

Original Python implementation under the repository license.
Run `python -m pytest -q test_periodic.py` for direct solves, time-domain
phase, simultaneous algebraic balance and input checks.
