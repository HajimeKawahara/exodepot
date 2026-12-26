# Can a sampling run miss substantial probability even with small observed weights?

A large importance weight can expose poor proposal coverage. A run with
no such draws can also have a blind spot. Probe its sampling density
using an **independent** integration of the same target. This can help
diagnose disagreement between evidence estimates in nested sampling
or between different proposals for a shared likelihood.

Let the donor supply quadrature volumes $v_i$ for measure $d\mu$ and
an integrand $f_i$ on those rows. For the recipient design, supply
the draw count density $d_i$ relative to that same measure, including sample
size. For example, use $n_s/V_s$ on shell $s$ when drawing $n_s$ points
uniformly in volume $V_s$. Fix a positive reference integral $Z$ and
a positive cutoff $a$. A single draw contributes more than $aZ$
where $f_i > a Z d_i$. This includes positive targets outside support.

On that region the routine returns

* the fraction of donor target mass, using weights $v_i f_i$,
* the expected number of recipient draws, integrating $v_i d_i$,
* the natural log of donor target mass **outside** the region divided by $Z$,
* the effective counts of donor terms for the first two sums, in that order.

Empty sums have zero effective count. Log zero is negative infinity.
Splitting a quadrature row changes the counts while conserving the
integrals. Effective counts alone cannot measure uncertainty.

For example, a unit interval has a final tenth containing 70% of the
target. Allocate ten independent draws with 0.1% probability each of
falling in that last tenth.

```python
import numpy as np
from coverage_check import compare

v = np.array([.9, .1])
f = np.array([.3, .7]) / v
d = 10 * np.array([.999, .001]) / v
print(compare(np.log(v), np.log(f), np.log(d), 0., threshold=1.))
```

The last tenth gets 0.01 expected draws. The outside log ratio is
$\log(0.3)$. Large mass and a small count are a warning, even if the
realized weights look regular. If the donor stores normalized posterior
log weights, recover log volumes by adding the donor log integral and
subtracting its log integrand on positive rows. Retain [selection
corrections](../two_phase_sampling/) if using a reference subsample.

Use finite positive reference scales and consistent likelihood constants.
An unknown volume, inaccurate donor or estimated density can invalidate
the comparison. Freeze allocation for this diagnostic. It gives no
calibrated miss probability for an adaptive run. It cannot diagnose a
region absent from both runs or repair a biased estimate. For pooling
identical likelihood lists consult [shared evidence](../shared_evidence/).

Developed for comparing spectral retrievals. NumPy and SciPy, [MIT](../../LICENSE).
Run `python -m pytest -q methods/proposal_coverage` from the repository root.
See the [synthetic tests](../../mceg/contracts/proposal_coverage.yaml).
