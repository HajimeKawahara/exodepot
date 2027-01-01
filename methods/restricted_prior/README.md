# Change a Gaussian prior on a fixed linear subspace

How much could a different field covariance change a retrieval that
only retains a few spatial modes? Keep the physical subspace and
likelihood fixed. A wider prior on the original field can also create
poor overlap in the retained coefficients.

```python
import numpy as np
from restricted_prior import restricted_prior

# Each draw is in the original white coordinates.
z = np.array([[0., 1.], [1., -1.], [0.5, 0.]])
basis = np.array([[1., 0.], [0., 1.], [0., 0.]])
cov = np.array([[1., 0., .4], [0., 1.2, .1], [.4, .1, 1.]])
a = np.linalg.solve(np.linalg.cholesky(cov), basis)
log_ratio, prior_fraction = restricted_prior(z, a)
weights = np.exp(log_ratio-log_ratio.max())
weights /= weights.sum()
print(weights, 1/(weights @ weights), prior_fraction)
```

The original centered field is `x = B @ z` with a unit Gaussian prior
on z. Restrict the new centered Gaussian to the same physical field
space by evaluating its precision on B. Pass `A = W @ B`, where W
whitens the proposed field. For a singular covariance first work on
its support and check that the retained space lies inside it. The
columns of A must be independent. Marginalizing the omitted modes or
selecting a new basis would answer a different question.

The normalized target to base log density ratio uses
$P=A^T A$ and equals
$\tfrac12\log\det P-\tfrac12 z^T(P-I)z$.
The calculation uses the singular values and right vectors of A.
The population fraction of effective samples under independent
**base prior** draws is $\sqrt{\det(2P-I)}/\det P$ when every
eigenvalue exceeds one half. It is zero for infinite second moment
and may underflow for little overlap. It does not estimate the ESS of
posterior samples. Check actual weights, time dependence and missing
support separately. Reweighting within one basin cannot determine its
posterior mass.

See [residual modes](../residual_modes) and [contrast slices](../contrast_slice).
Developed for [DORAEX](https://github.com/HajimeKawahara/doraex).
MIT license. Run `python -m pytest -q methods/restricted_prior` for
the [conditioning and integration checks](../../mceg/contracts/restricted_prior.yaml).
