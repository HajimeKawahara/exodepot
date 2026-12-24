# Ordered line profiles with a strength budget

Bound a signed statistic of an emission line given a peak, integrated
strength and interval of local line centers. The intensity at a velocity
closer to all allowed centers must be at least as high. This relaxes
positive mixtures of symmetric peaks that decrease away from line center.
Use [ordered_profiles](../ordered_profiles/) for the peak alone.

```python
from methods.ordered_budget.budget import budget_profile

upper, profile, price = budget_profile([2, -1, 2], radius=0, budget=1.5)
assert abs(upper - 1.5) < 1e-12
```

Use an odd uniform velocity grid centered on the interval. Round the
half-width up to grid cells. After applying the instrument adjoint,
put one signed statistic per row and velocities on the last axis.
For spacing dv, peak limit B and rectangular integral limit A, use
budget A / (B dv). Multiply the returned upper value and profile by B.
The optional interpretation of price is the coefficient of the allowed
profile sum in the upper bound. Rows have independent budgets.

For any nonnegative price p, subtract p from every weight. The maximum
of the resulting objective over unit-height ordered profiles, plus p
times the budget, bounds the desired maximum. Start with a maximizing
profile at zero price. If it costs too much, bracket the budget between
it and the empty profile. At the price where the two objectives agree,
their convex combination exhausts the budget. If a better binary profile
exists at that price, replace the endpoint on the same side as its sum.
The gap between the two integer sums shrinks until primal and dual
objectives agree within roundoff. For equal weights many optima can exist.

Original NumPy implementation using the SciPy-backed order oracle.
The bound concerns the sampled order. Check physical realizability,
grid error and floating point scaling separately. Compare small grids
against dense linear programs with all ordered pairs.

```sh
python -m pytest -q methods/ordered_budget/test_budget.py
```

[Scoped MCEG record](../../mceg/contracts/ordered_budget.yaml)
