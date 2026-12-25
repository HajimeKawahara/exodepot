# Recheck expensive integrals on a probability sample

A cheap approximation can rank weighted draws from several competing
models. Which rows deserve an expensive forward evaluation? This is
two-phase sampling on a **fixed finite table**, with independent Bernoulli
inclusion (Poisson sampling) in phase two. The table could be quadrature
terms from [shared_evidence](../shared_evidence/), after exploration.

Give `inclusion` a nonnegative score per row, for example a mixture of
normalized approximate masses across columns. Mix a positive fraction of
uniform mass into the scores, then choose c so that
$\pi_i=\min(1,c s_i)$ sums to the desired expected count. The count is
random. Draw once and keep the same indices for all columns. Supply
`estimate` with the **target** log contributions on these rows, before any
inclusion correction, and their original probabilities.

```python
import numpy as np
from scipy.special import logsumexp
from poisson_totals import inclusion, estimate

p = inclusion([99, 3, 1], expected=2)
keep = np.random.default_rng(2).random(len(p)) < p
target = np.log([[10., 15.], [2., 3.], [1., 1.]])[keep]
logs, relative = estimate(target, p[keep])
log_total = logsumexp(logs, axis=0)
print(keep, log_total, np.sqrt(np.diag(relative)))
```

For row vector $m_i$ in linear units put $a_i=m_i/\pi_i$.
By [Horvitz and Thompson](https://online.stat.psu.edu/stat506/Lesson03),
the sum of selected $a_i$ is unbiased for the table totals. Independent
selection gives an unbiased covariance estimate
$\sum_{i\in S}(1-\pi_i)a_i a_i^T$. The returned matrix divides each entry
by both **estimated** totals. It approximates log covariance for small
relative errors. A log ratio uses both diagonal terms minus twice the
cross term. The logs, ratios and normalized weights have no unbiasedness
guarantee. This accounts only for the selection step.

* Each row must include its original quadrature or importance weight.
  Replacing a log likelihood adds the target minus the approximate log
  likelihood to the original log contribution. Keep normalizations.
* Empty selections yield a zero total. The function rejects them and
  other zero sampled totals because normalization is undefined. Do not
  condition on success or cap the number of selected rows.
* Wrong rankings can make rare terms dominate and the estimated variance
  misleadingly small. Check independent replicates, overlap and a census
  where feasible. For a fixed count or dependent selection the covariance
  formula generally fails. This does not repair a missing mode or assess
  physical adequacy.

Developed for transmission spectra. NumPy and SciPy, [MIT license](../../LICENSE).
From the repository root run `python -m pytest -q methods/two_phase_sampling`.
The [verification](../../mceg/contracts/two_phase_sampling.yaml) enumerates
every sample of a four-row population.
