# Minimum load in a positive mixture

Given a signed linear statistic of several independent experiments, how
much of a resource must be spent to reach a target? A component may
have a different response on each visit. Give each visit unit budgets
for mixture weight (e.g. emitting area) and a second quantity (e.g.
incident radiation). Choose nonnegative weights independently between
visits. Minimize the largest load or its equally weighted mean.

```python
from methods.mixture_load.load import minimum_load

peak, lower, weights = minimum_load([[4.], [1.]], [1.], [1.], 3.)
assert abs(peak - .6) < 1e-10
```

Rows are visits and columns are components. The response target refers
to the sum over all entries of response times weights. Include exposure
weights in response if needed. Flux and cost are nonnegative vectors per
unit component. A zero cost component can still consume both budgets.
If responses are per-component upper limits, the minimum gives a lower
bound for the experiment. The returned mixtures may then be impossible.

Original SciPy HiGHS linear program. The dual prices are clipped and
repaired against all columns. For peak cost their load prices sum to at
most one. Raising each local weight price by the largest remaining
shortfall covers every column in that row. Both the resulting lower
bound and the optimizer are subject to floating point tolerances.
Rescale responses, target and cost to order unity before solving.
Inter-visit coupling and nonlinear transfer need separate treatment.

```sh
python -m pytest -q methods/mixture_load/test_load.py
```

[Scoped MCEG record](../../mceg/contracts/mixture_load.yaml)
