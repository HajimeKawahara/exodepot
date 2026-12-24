# Positive mixtures with a residual radius and budgets

Fit a measured vector with many template columns. Each component can have
an area, a power requirement or another linear cost. Fit whitened
measurements and templates when using chi-square distances.

```python
from mixture import conic_mixture

fit = conic_mixture([[2, 1]], [1], [[1, 1]], [1], cost=[1, 3],
                    radius=.1, penalty=10.)
assert abs(fit.objective - .45) < 1e-7
```

With weights w and slack t both nonnegative, minimize cᵀw + k t subject
to ‖y − Xw‖ ≤ R + t and Aw ≤ b + vt. Row zero sets a hard budget for
every component with strictly positive coefficients. All hard limits
must be positive. Optional nonnegative v allows a linear trade between
slack and other limits, including lower bounds with both signs reversed.
For a pure residual fit leave costs and radius at zero with hard limits.
A positive slack in a penalized fit is no proof of infeasibility.

This original implementation solves restricted second-order cone programs and
prices every column before adding another batch. It rescales the dual
to ‖u‖ + vᵀp ≤ k with p nonnegative and raises the first price to ensure
Xᵀu − Aᵀp ≤ c. Then yᵀu − R‖u‖ − bᵀp is a lower bound. The feasible fit
gives the upper bound. Inspect their difference even on early exit.
Use similar scales and check floating point residuals. The bounds cover
only the supplied columns. For independent observations with a single
linear target see [mixture_load](../mixture_load/README.md).

Run `python -m pytest -q methods/conic_mixture/test_mixture.py` with
NumPy, SciPy, Clarabel and pytest. See the [numerical record](../../mceg/contracts/conic_mixture.yaml).
