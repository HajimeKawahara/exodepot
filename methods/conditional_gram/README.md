# Conditional Gaussian prediction from two Gram matrices

Does a nuisance fit on control data predict a protected signal? Compare the
learned mean with the uncertainty it adds. Keep only small inner products
when the original arrays are large.

```python
import numpy as np
from methods.conditional_gram.transfer import predict

rng = np.random.default_rng(11)
train, test = [rng.normal(size=(n, 5)) for n in (30, 12)]
train[:, 1] = 0  # the template has no support in the control rows
s, t = train.T @ train, test.T @ test
r = predict(s, t, keep=2, scale=0.5)
gain = (t[0, 0] - r.gram[0, 0] - r.logdet) / 2
mean_only = (t[0, 0] - r.plugin[0, 0]) / 2
assert np.all(r.mean[:, 1] == 0)
```

Both designs concatenate retained columns A and nuisance columns B.
In this example A contains a residual and a template. Whiten the rows
before forming Grams in exactly the same column convention. Given
coefficients, training and test errors must be independent with identity
covariance. For correlated data supply **conditional innovations** for
the test rows, transforming every response as well as the data. A
difference of full and training Grams works only when that difference
has the conditional interpretation.

The nuisance coefficients have independent centered Gaussian priors of
common standard deviation `scale`. Each column of `mean` gives the
training posterior mean for one response. With that mean M and posterior
covariance P, form E = A − B M on the test set. The plug-in Gram is EᵀE.
The predictive Gram is Eᵀ C⁻¹ E for C = I + B P Bᵀ. The returned log
determinant is log det C. The example compares Gaussian log densities in
nats to a zero correction at the same fixed noise. To assess leakage of
an injected signal, include its template in **both** blocks. An injection
in the training rows changes the fitted nuisance mean.

Use NumPy float64 and run `python -m pytest -q methods/conditional_gram`.
The tests compare to direct conditioning in observation space and check
duplicate modes, an injection and the zero-scale limit. Large scales,
badly conditioned designs and Gram subtraction can lose precision.
Check small differences with a direct solve. For a common scale grid
on a single data block see [gaussian_scale_path](../gaussian_scale_path).
