# Separate evidence integrals from shared forward calls

An expensive prediction can serve several likelihoods on the **same**
normalized prior. Sample a positive mixture, then recover a log evidence
and a posterior for each alternative. This is useful for comparing what
different reductions retain. Multiplying their likelihoods could count the
same photons twice. Run distinct physical models separately.

For log likelihood columns `ℓ` and fixed shifts `s`, use the proposal log
likelihood `q = logsumexp(ℓ + s)`. Given normalized proposal posterior log
weights `w` and log evidence `z`, each contribution for column `j` is
`w + z + ℓⱼ − q` in log space. Summing over draws removes the effect of
the shifts. All logs are natural. Absolute evidences require normalized
likelihood densities with consistent data measures.

```python
import numpy as np
from scipy.special import logsumexp
from integrals import split

log_prior = np.log([0.2, 0.3, 0.5])
ll = np.array([[-1., -603.], [-3., -601.], [-8., -602.]])
shifts = [0., 600.]
mass = log_prior + logsumexp(ll + shifts, axis=1)
z = logsumexp(mass)
out = split(ll, shifts, mass-z, z)
print(out.log_z, out.ess, out.peak)
```

The NumPy and SciPy core takes `ll[draw, integral]` **before** shifting.
Keep the original draw order, including auxiliary predictions. Use the
same order in [contrast updates](../contrast_update). Inspect the effective
sample size and largest posterior weight separately for every integral.
A joint stopping criterion can leave a column dominated by very few draws.

## Optional nautilus runs

The adapter uses `nautilus-sampler==1.0.6` and h5py. The test includes an
example with three analytic integrals, checkpoint recovery and pooling.
Call `integrate(evaluate, shifts, ndim, seed=…, n_live=…, n_eff=…)`.
The deterministic callback receives one unit cube point, applies the
prior transform, and returns two vectors of fixed length, the unshifted
log likelihoods and auxiliary predictions. The latter may be empty.
Return at least two terms and a finite mixture log likelihood on every
draw. `Run.points` stays in cube coordinates. `Run.marks` contains the
predictions and `Run.estimate` has the same fields as `split`.

Use a fresh `checkpoint` path. For continuation, pass a trusted, completed
checkpoint as `restart` and a different, unused output path. Keep the
transform, callback, order, shifts and sampler configuration fixed apart
from increasing the sampling goal. A spot check recomputes up to 15 saved
rows. It cannot establish equivalence of arbitrary functions.

`pool(a, b)` combines independent final runs using the same callback
object, model and cube. Shifts may differ. Never pool a pilot with its
continuation or reuse a pooled result. The adapter checks draw overlap,
order and shell membership. It relies on the caller to keep any external
callback state fixed. For a draw `x`, sum `n/V` across the containing
shell of each run, using post-exploration counts and estimated volumes.
Divide each likelihood by that total density. Inspect `share` and
`delta_log_z` (individual minus pooled) per run and integral. Adaptive
sampling and estimated volumes preclude a rigorous error guarantee.
Recheck shell semantics after sampler upgrades.

Adapted from transmission spectroscopy work in
[exojax-examples](https://github.com/HajimeKawahara/exojax-examples).
[MIT license](../../LICENSE). Run from the exodepot root.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q methods/shared_evidence/test_integrals.py
```

[Scoped MCEG record](../../mceg/contracts/shared_evidence.yaml)
