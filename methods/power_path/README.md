# Predictive scores along a power posterior path

A held block may concentrate its predictive density on very few draws. Fit
intermediate powers of its likelihood with all other terms fixed. Supply
the **unpowered** log likelihood of just this block on each fit. A constant
baseline can be subtracted for a predictive log ratio. Retain normalizations
that differ between fits. Use equal weight per draw.

```python
import numpy as np
from methods.power_path.ratios import power_path

# At powers 0, 1/2 and 1, two states have odds 1, 3 and 9.
x = np.array([[0.] * (20 - k) + [np.log(9.)] * k for k in (10, 15, 18)])
p = power_path([0., .5, 1.], x[:, None, :], 5)
print(p.increments.sum(axis=0))  # both log(5)
```

For a step of width h from a to b the identity is
log E_a[exp(h l)] = -log E_b[exp(-h l)] for l the added log likelihood.
Rows are steps. Column zero uses the lower power and column one the upper
power. Check agreement and the separate Simpson integral of mean l over
power. Quadrature can be biased even with exact state frequencies.

Use independent stationary fits at each power and finite l on common
support. Inputs have axes power, chain, draw. Batch size divides each chain.
Use `np.linalg.norm(p.mcse, axis=0)` for approximate separate path errors
under independent fits and adequate batch sizes. Forward and reverse totals
share draws. Compare them as diagnostics. The maximum weight and inverse
sum of squared weights measure concentration only. They cannot detect missing
modes or correct for autocorrelation. Refit with a finer ladder if needed.
No sampler or model selection is included.

This implementation of the stepping-stone identity uses the local
`paired_prediction` and `shared_evidence` utilities. Test from the repository root
with `python -m pytest -q methods/power_path`. Synthetic examples only.
