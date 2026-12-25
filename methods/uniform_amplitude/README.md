# Uniform amplitude in a Gaussian likelihood

For a whitened measurement y and template m, put b = yᵀm and q = mᵀm.
Given a uniform prior for a between finite bounds, return the log of the
mean of exp(a b − a² q / 2). This log ratio can be summed with prior log
weights before integrating other template parameters. It includes the
prior normalization even when interval lengths differ.

```python
import numpy as np
from amplitude import log_average

y = np.array([1., 2.])
m = np.array([[1., 1.], [2., -1.], [0., 0.]])
v = log_average(m @ y, (m * m).sum(axis=1), 0., 1.)
assert v[0] > v[2] > v[1]
```

NumPy and SciPy are required. Arrays of real scores, squared norms and
bounds broadcast. An orthogonal nuisance projection or a common Gaussian
covariance can be absorbed into y and m. Keep separate any normalization
terms that vary between hypotheses. Amplitude-dependent covariance and
multiple coupled scales require a different calculation.

The integral is scaled at its maximum and evaluated with erf or erfcx.
Four-point quadrature avoids cancellation near a flat interval. The
linear limit neglects quadratic curvature below roundoff on the relevant
scale. Products such as width times score must fit in float64.
