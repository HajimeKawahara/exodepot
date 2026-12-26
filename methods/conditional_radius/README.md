# Conditional residual size in a Gaussian mixture

Does an uncertain calibration predict both the observed level of a
spectrum and its remaining shape? Whiten with a common noise covariance
and choose a fixed origin and a unit axis independently of the observation.
A grid of possible means induces a mixture. Inspect the axis measurement
first, then the residual energy in the orthogonal space. An extreme
value on the axis can change the expected size of the residual.

```python
import numpy as np
from methods.conditional_radius.radius import check

y = np.array([0.8, 1.25])
grid = np.array([[-1.5, 0.], [0.5, -2.5], [2., 1.]])
z = check(y[0], y[1]**2, 1, grid[:, 0], grid[:, 1]**2, np.log([.5, .3, .2]))
print(z.axis_p, z.radius_p, z.combined_p)
```

Use unit variance, an observed scalar x, a squared residual norm q
and the dimension d **after** removing the axis. Supply the projected
means a, squared norms of the perpendicular means b and prior log
weights on the same components. For each component x is normal with
mean a, independently of q which follows a noncentral chi square with
d degrees of freedom and noncentrality b. Evaluate the mixture CDF of
x. Multiply the prior weights by the component densities at x and
normalize before evaluating the mixture CDF of q.

Under this predictive law the two percentiles are independent uniforms.
The result contains both CDFs, their two-sided tails and Fisher's
combined probability using four degrees of freedom. Both tails are
evaluated directly. Extremely small probabilities may underflow.
Use finite values in range after squaring and check grid convergence.

The check loses the sign and direction of the orthogonal residual.
Keep tests of specific features. The calibration depends on the true
distribution of the means. It does not allow fitting the grid, origin,
axis, covariance or weights to the same observations. For obtaining
whitened coordinates after linear conditioning see
[conditional spectra](../conditional_spectra).

Original NumPy and SciPy implementation under the repository license.
Run `python -m pytest -q methods/conditional_radius` from the root.
The two-dimensional check uses an independent interval calculation.
