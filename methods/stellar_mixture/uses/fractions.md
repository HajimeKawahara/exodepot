# When does a mixture reproduce a covering fraction?

For one active spectrum with intensity ratio r, use the two endpoint
spectra 1 + f (r − 1) as columns. Mixing them spans the whole interval
of covering fractions f. This gives a check against the independent
[fraction bound](../../stellar_contamination_bound/).

With a quiet transit chord and unit depths, the signed statistic
1/(1 + f) − (25/27)/(1 + 3f) peaks at f = 1/2 with value 8/27.
Subdividing the disk interval tightens the mixture bound.

```python
import numpy as np
from methods.stellar_contamination_bound.contamination import envelope
from methods.stellar_mixture.mixture import support

h = np.array([1., -25/27])
r = np.array([[2.], [4.]])
quiet = np.ones((2, 1))
scan = envelope(h, quiet, r, [[0., 1.]], [[0., 0.]], intervals=99)
flux = 1 + (r - 1) * np.linspace(0., 1., 100)
parts = [support(h, flux[:, i:i+2], quiet) for i in range(99)]
assert scan.sampled[0] < 8/27 < max(p.upper for p in parts) < scan.upper[0]
np.testing.assert_allclose(max(p.value for p in parts), 8/27, rtol=0, atol=1e-14)
```

The upper limits were 0.29629808 for the 99 mixture segments and
0.29652838 for the 99-step scan. A single mixture segment gave 0.31959372.

Keep the component choices paired when disk and chord share a temperature.
For example, take ratios (0.5, 1) and (1.5, 1), both fractions fixed at
0.2, unit depths and weights (1, −1). Each paired contrast is zero.
Independent mixtures allow the brighter chord over the darker disk,
giving 1.1/0.9 − 1 = 2/9. This changes the allowed spectra.

Synthetic checks at [84c06e4](https://github.com/HajimeKawahara/exodepot/tree/84c06e472aede5dc4ecddd285b4daa245f4e9f54)
with Python 3.12.2 and NumPy 2.1.0. Run from the repository root.
