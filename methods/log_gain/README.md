# Signed log gain with a common continuum

For signed coefficients w, bound the weighted sum of log intensity
increments from adding nonnegative light x to a grey continuum c.
The scale b converts light to a dimensionless pixel ratio. It may vary
across the line. With 0 ≤ c ≤ C and 0 ≤ x ≤ d, each term is

    w log(1 + b x / (1 + b c)).

```python
import numpy as np
from methods.log_gain.chords import gain_chords

a, z = gain_chords([-1., 1.], [2., .5], .2, 1.)
x = np.array([.1, .2])
upper = max(a @ x, z @ x)
```

For positive weights use the derivative at x = 0. For negative weights,
Jensen's inequality bounds the average derivative from below by
b / (1 + b c + b d / 2). Write each reciprocal as 1 / (a + h t)
where h = b C and t = c / C. The chord through the endpoints overstates
the reciprocal by a factor of at most 1 + h² / (4 a (a + h)).
Use the chord for positive coefficients. Divide by this factor for
negative coefficients. Then a linear interpolation between the two
arrays of coefficients bounds the sum from above.

Maximize over allowed profiles at each endpoint and take the larger
result separately for each group of pixels with a common continuum.
An instrument adjoint can be applied to both endpoints. Use peak
bounds valid after sampling and blurring. This treats only the gain.
See [line_integral_bounds](../line_integral_bounds/) for the baseline
and for loss terms. Check scaling and floating point errors separately.

Original NumPy implementation. The synthetic tests include mixed signs,
shared continua, broadcasting and the zero continuum limit.

```sh
python -m pytest -q methods/log_gain/test_chords.py
```

[Scoped MCEG record](../../mceg/contracts/log_gain.yaml)
