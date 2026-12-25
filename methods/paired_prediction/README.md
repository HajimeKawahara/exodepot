# Paired posterior predictive scores

Compare hypotheses that share a training posterior and differ only at prediction
time. For example, two geometric projections may agree on the training views.
Keep the same draws for both and preserve the order within each chain.
Run the example from the repository root.

```python
import numpy as np
from methods.paired_prediction.prediction import paired_prediction

# Two chains, 400 retained draws, two alternatives and three test blocks.
x = np.random.default_rng(22).normal(size=(2, 400, 2, 3))
score = paired_prediction(x, 40)
print(score.difference[1], score.mcse[1])
```

Supply log likelihoods with the same observations and units throughout. Include
all normalization terms for absolute densities. Blocks must be independent
given each draw. For correlated data use a single **joint** conditional
log density as the last axis. Integrate any shared test nuisance after
combining its blocks. Log likelihoods of zero probability may be negative
infinity. Every alternative needs at least one draw with joint support.

For each alternative sum log likelihoods over blocks, then take the log mean
density over all draws with [shared_evidence](../shared_evidence).
This order retains dependence through shared parameters. Differences are
relative to alternative zero. For B equal contiguous batches, let W be each
batch's fraction of the total density. The estimated Monte Carlo standard
error of a difference is sqrt(B/(B−1)) times the norm of the difference
between the two W columns. This is the batch means delta method for a log ratio.

Require converged equal-weight chains and check several batch lengths larger
than the dependence time. Large maximum draw weights, few batches or unvisited
modes can invalidate this estimate. The MCSE measures integration noise only.
It gives no uncertainty across possible observations or correction for model
selection. Density ratios can be unstable if any alternative has poor support.
Use finite values in floating point range after subtraction of common offsets.

Run `python -m pytest -q methods/paired_prediction/test_prediction.py`
from the repository root with NumPy and SciPy. Original implementation under
the repository license.
