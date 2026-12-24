# Linear separation of two spectral families

Which signed combination of channels separates uncertain predictions,
even with an unknown continuum? Find a close pair of mixtures in two
finite convex hulls. Turn their difference into detector weights and
check the resulting gap against **every** supplied template.

```python
import numpy as np
from scipy.special import ndtr, ndtri
from separation import separate

A = np.array([[3., 2., 2.], [1., -1., 1.]])
B = np.array([[-1., 0.], [-1., 1.]])
C = np.eye(2)
fit = separate(A, B, C, alternatives=[4*C])
if fit.status == "separated":
    print(fit.weights, fit.gap, fit.upper, fit.worst_sd)
    # One-sided size 0.05 under the common reference Gaussian noise C.
    print(ndtr(ndtri(0.05) + fit.gap))
```

Use NumPy and SciPy. Each column of `A` and `B` is one spectrum in the
same channel order and units. Use a positive definite reference noise
covariance `C` in squared units and optional additive `nuisance` columns
such as a constant and a slope. Whitening precedes projection onto the
orthogonal complement of that design. Check near-dependent columns
against the relative singular value cutoff of 1e-12.

The search fits two simplices with SLSQP. It adds the worst endpoints
from the complete families to the working set. The returned weights have
unit reference noise and annihilate the nuisance columns. A positive
`gap = min(w @ A) − max(w @ B)` is a lower bound on the best linear gap.
The projected whitened distance between the feasible mixtures
`A @ mixture_a` and `B @ mixture_b` supplies `upper`. Check the difference
between the bounds even after solver success. `steps` limits the search.
`overlap` means distance within `tol` in reference noise units. `unresolved`
means no positive direction was found before stopping. Both return
`weights=None`. No guarantee extends to templates outside the given hulls.

`worst_sd` includes the reference and each supplied alternative noise
covariance for the returned weights. The optimization uses only the
reference. The power example assumes fixed weights and a common known
Gaussian covariance, with threshold set at the highest mean in `B` plus
the one-sided reference quantile. For independent identical repeats
replace the gap by `sqrt(n) * gap`. Recalibrate the threshold for other
noise laws. A feasible mixture may be physically unrealizable, so this
distance alone cannot bound the power of arbitrary tests.

Use the [stellar contamination bound](../stellar_contamination_bound)
to recheck a fixed statistic over continuous covering fractions.
For separation after observing exact bin means, see the
[conditional filter example](../conditional_spectra/uses/separation.md).

Adapted from transmission spectroscopy work in
[exojax-examples](https://github.com/HajimeKawahara/exojax-examples).
[MIT license](../../LICENSE). Run from the ExoDepot root.

```sh
python -m pytest -q methods/spectral_separation/test_separation.py
```

[Scoped MCEG record](../../mceg/contracts/spectral_separation.yaml)
