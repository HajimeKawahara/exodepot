# Line support with a column budget

A backlit spectral line can fit a signed measurement yet require
an excessive population of the lower or upper atomic level. To price
those requirements separately, subtract

    h T + p ∫ S(t) dt,     0 ≤ t ≤ T,

from the contrast in [source_rise](../source_rise/README.md).
Here T is the unknown terminal optical depth, and S is the unknown
source under a ceiling and a limit on any inward rise. Both costs must
be nonnegative. Use a linear combination of the prices to penalize
an integrated opacity corrected for stimulated emission.

```python
from methods.priced_source.priced import priced
import numpy as np

w = np.array([1., -1., 1.])
lo, hi = priced(w, -w, [.1, 1., .1], np.linspace(0., 8., 401),
                1., .4, .25, .02, .03)
```

Set `JAX_ENABLE_X64=true`. The arrays of contrast and attenuation
weights have the spectral axis last. Profile and increasing depth
knots starting at zero are vectors. Other parameters broadcast over
contrasts. Both outputs have the broadcast batch shape. The depth
limit is the last supplied knot and the range includes zero.

For a constant opacity shape, the extra fictitious opacity
ε = relative / max(T) and emission weight −p/ε subtract
p ∫ S(t) exp(−εt) dt. This undercharges the source by at most
p max(S) ε T²/2. Correct the feasible lower bound at each right
endpoint by that amount. The right endpoint also gives the maximum
depth cost there. For the upper bound use the left endpoint for the
minimum depth cost and allow the undercharge. The same terminal
depth controls background loss. Refine depth intervals to narrow
the bounds. Avoid extreme units that overflow the intermediate
weights and allow for ordinary floating point rounding.

For any λ > 0, an upper bound U on a linear measurement minus λ
times a resource implies a resource cost of at least (target−U)/λ.
The physical conversion, angles, and applicability of the common
opacity shape must be checked separately.

Run `python -m pytest -q methods/priced_source/test_priced.py`.
[Scoped MCEG record](../../mceg/contracts/priced_source.yaml)
