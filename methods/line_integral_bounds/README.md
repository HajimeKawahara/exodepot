# Bounds on integrated line strength

What is the least total emission needed for a signed detector statistic?
No parametric velocity distribution is required. This method combines a
logarithmic observation, an unknown grey continuum and a linear instrument
response. It also supports line profiles with a minimum Gaussian width.

```python
import numpy as np
from integral import log_envelope, area_support

# Two detector pixels averaging three flux density samples at spacing 0.2.
operator = np.array([[0.75, 0.25, 0], [0, 0.5, 0.5]])
bias, plus, minus = log_envelope([4, -1], [0.1, 0.4], 0.1)
upper = area_support(plus @ operator, step=0.2)
statistic = 0.12
minimum_area = max(0, statistic - bias) / upper
```

For signed weights w and nonnegative scale b, the statistic is a sum of
w log(1 + b(c + E − A)). The last axis runs over pixels. Each row has
one continuum c between zero and the supplied bound. E and A are
nonnegative emission and loss after the instrument. Total flux c + E − A
must be nonnegative. In the example set A to zero. A fixed response must
map nonnegative signals to nonnegative pixel values. The scale can absorb
known multiplicative factors. A data-dependent projection requires its
own validation.

The returned bias bounds the contribution of c. It sums positive terms
of a seventh-order polynomial in the normalized continuum and an absolute
eighth-order remainder. The bound is most useful when b times the
continuum bound is small. The remaining statistic is at most
plus · E + minus · A by the mean value theorem. An optional upper bound
on total flux tightens the derivative range. Apply each weight vector
to the instrument by its transpose before limiting the profile.

For arbitrary nonnegative grid values, area is the rectangle sum times
the grid spacing. With positive sigma, area is the integral on the full
real line of a mixture of unit-area Gaussians. Centers are unrestricted.
Any broader Gaussian is itself such a mixture with common width sigma.
The method evaluates the response at grid centers by convolution. It
bounds interpolation error by the spacing squared times the maximum
absolute second derivative divided by eight. A separate tail term covers
truncation and centers outside the grid. The result is a floating-point
upper estimate, subject to roundoff. Check spacing and instrumental
sampling separately.

For multiple independent profiles with a common area ceiling, sum the
biases and upper responses before dividing. A nonpositive response
cannot explain an excess above the bias. Uncertainty in the statistic
or model is a separate input to any inference.

Developed for exojax-escape. MIT license. Requires NumPy and SciPy.

```sh
python -m pytest -q methods/line_integral_bounds/test_integral.py
```

[Scoped MCEG record](../../mceg/contracts/line_integral_bounds.yaml)
