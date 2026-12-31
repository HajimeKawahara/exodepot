# Covariance of disjoint bins after fitting nuisance terms

Do adjacent velocity bins share errors after continuum subtraction or stellar
removal? Compute the covariance of weighted sums without a pixel covariance matrix.
This method uses NumPy and SciPy and is original work under the repository license.

```python
import numpy as np
from methods.projected_bins.propagate import covariance

ids = np.array([[0, 0, 1, -1]])
# Subtract the mean over all four columns before binning.
c = covariance(ids, 1., np.empty((1, 0)), np.full((4, 1), .5), 2)
np.testing.assert_allclose(c, [[1., -.5], [-.5, .75]])
```

For a white noise matrix E of independent unit-variance entries, use residuals
R = (I − UUᵀ) E (I − VVᵀ). Pass fixed orthonormal bases U and V as left and right.
Each output is the covariance of sums of weights times R in bins with the same
integer label. A label of −1 omits the sample from direct sums only. To form
inverse-variance means in physical units for inverse errors w, bin the whitened
residuals with weights w and divide the sums by the binned w². Divide the covariance
on both axes by those same denominators. Add independent block covariances before
normalizing. Empty bins have zero weight and no defined mean.

A diagonal term suffices before projection. Subtract the two removed Gram matrices
and restore their intersection. Storage scales with the number of bins times each
axis length times the opposite nuisance rank, plus sparse indexing and the output.
Large numbers of bins or high ranks can still be expensive. Near cancellation can
leave roundoff in exactly null modes. Compare to a dense reference before inverting.
Use only for disjoint sums and rectangular arrays. Mask before whitening if needed.
The result conditions on the supplied bases and omits the uncertainty of estimating
them from noisy data. It cannot correct unknown correlations in the input.

```sh
python -m pytest -q methods/projected_bins
```

[Scoped MCEG record](../../mceg/contracts/projected_bins.yaml)
