# A measured color or band contrast after stellar correction

For a single visit let y be the measured depth vector and C its positive
definite covariance. Remove an unknown scalar offset c before multiplying
by the stellar disk to chord flux ratio r. Each of the two spectra is an
independent convex combination of positive templates with weights shared
across wavelengths. For a fixed signed contrast h, bound

    sum h_i r_i (y_i - c) <= upper + |c| offset_response
    sqrt((h r)^T C (h r)) <= sd

`upper` bounds a signed quantity and can be negative. For a lower limit
apply the same call with negated weights and reverse the sign. With
independent visits, add the bounds on measured contrasts and add the
variance bounds in quadrature for the combined standard deviation.

```python
import numpy as np
from methods.corrected_contrast.correction import Corrected

flux = [[1., .96], [1., .99]]
visit = Corrected([1000., 950.], np.diag([16., 25.]), flux, flux)
limit = visit.bound([-1., 1.])
print(limit.upper, limit.offset_response, limit.sd)
```

Template columns must describe **channel** flux ratios in a common
normalization. This assumes a multiplicative factor after sampling.
Check the effect of mixing unresolved lines inside each channel.
Numerator and denominator roles reverse for a forward contamination.
Offsets and depths use the same units. A slope can use inverse wavelength
weights. Templates and weights are treated as fixed. Selecting a contrast
from the measured depths needs a separate statistical calibration.

The signed bounds call [stellar_mixture](../stellar_mixture). For the
variance, bracket the corrected weights by a box with center a and radius b.
Expanding about a gives an upper bound aᵀCa + 2 bᵀ|Ca| + bᵀ|C|b.
This is conservative even with negative correlations and can lose power
for broad templates. These are floating point calculations without
outward rounding. Use well-scaled inputs and check limiting cases.

Original NumPy code under the repository license. From the repository root,
run `python -m pytest -q methods/corrected_contrast/test_correction.py`.
