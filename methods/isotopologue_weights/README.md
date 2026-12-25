# Vary isotope ratios across mixed line lists

How can an atmosphere change its ¹³C/¹²C ratio without counting an
isotopic abundance twice? Some line intensities include a reference
isotopologue fraction. Others are per molecule of that isotopologue.
Check the actual data and reader settings. Use this when combining,
for example, isotope-specific ExoMol data with reference-weighted
HITRAN data in an ExoJAX model.

```python
from methods.isotopologue_weights.weights import partition
import numpy as np

f = np.array([[.72, .08], [.81, .09]])
change = [[1., 3.], [1., 3.]]
included = [[False, False], [False, True]]
x, w = partition(f, change, included)
np.testing.assert_allclose(x, [[.60, .20], [.675, .225]])
np.testing.assert_allclose(w, [[.60, .20], [.675, 2.5]])
```

Use one row per molecular family. Supply the original fractions of
the parent molecule for the changing group on the last axis. In this
synthetic example the first two components of each family share
80% and 90% of their parent, respectively. The remaining amounts
stay fixed outside these arrays. The ratio of the second component
to the first triples in both rows. Multiply the parent abundance by
**w** for each line list. Use **x** for counting molecules. Neither
weight changes the total number of molecules. Recompute the mean mass
separately if it matters.

For reference f and factors r use x proportional to f r, with the
original group sum. Divide x by f only for intensities already
weighted by f. A zero multiplier removes an isotopologue. A zero
reference is unsupported. All arrays must have the same shape and
the mask must be boolean. Use ordinary double precision fractions.
Extreme scales can raise a floating point exception.

Run `python -m pytest -q methods/isotopologue_weights/test_weights.py`.
The synthetic molecule counts check all four intensity conventions
for a pair. This NumPy helper assumes linear mixing at fixed line
data. It supplies no cross sections, isotope masses, chemistry or
constraints between molecular families. Applying the same factor
to two pairs need not enforce a common isotope ratio if the reference
ratios differ or other isotopologues change.
