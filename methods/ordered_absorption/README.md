# Saturated absorption with ordered optical depths

How large can a signed line measurement be if both the integrated optical
depth and the range of line centers are known? Maximize

    w · (1 − exp(−t))    with    t ≥ 0,  sum(t) ≤ B

If sample i is at least as close as j to every allowed center, require
tᵢ ≥ tⱼ. Positive mixtures of symmetric profiles decreasing away from
their centers obey this order. The converse need not hold.

```python
from methods.ordered_absorption.absorption import ordered_absorption

lo, hi = ordered_absorption([2, -1, 2], radius=0, budget=1.5)
assert abs(hi - 1.1804080208621) < 1e-12 and hi - lo < 1e-12
```

The wings force absorption in the negatively weighted center. Equal depths
give 3(1 − exp(−0.5)). Dropping the order gives 2.110534. Replacing
absorption by an [ordered fraction with sum ≤ B](../ordered_budget/) gives 1.5.

Use one odd uniform velocity grid centered on the allowed interval. Round
its half-width up to `radius` grid steps. Divide integrated optical depth
by the grid spacing to get B. Supply signed weights after applying the
instrument transpose. Each output has the shape of the budget input.
Assume pure attenuation with equal cost per cell. Emission, unresolved
sampling and physical realizability require separate checks.

## Why projecting the weights works

Let r be the [Euclidean projection](../ordered_projection/) of w onto
the cone of nonnegative ordered vectors. For any ordered absorption z,
(w − r) · z ≤ 0 by the projection inequality. Maximize r · z by
[allocating depth freely](../absorption_budget/). At price p this gives
z = max(0, 1 − p/r), with zero at r = 0. This function preserves order,
ties and zeros. On a finite grid r ± εz therefore both belong to the cone
for sufficiently small ε. The same projection inequality now gives
(w − r) · z = 0. One projection works for every budget.

After any number of sweeps the projected weights are ordered, so z
is feasible. Evaluate it with the original w for a lower bound.
Every feasible fraction is at most 1 − exp(−B) in each cell.
For an upper bound add to r · z the
[maximum of w − r over unit-height ordered profiles](../ordered_profiles/)
times 1 − exp(−B). Increase `sweeps` if the gap is large. Bounds are
subject to roundoff, especially near ties and at extreme scales.

Derived in the first ExoDepot [Cleanup](../../README.md#cleanup).
MIT license. Run the independent constrained fits with NumPy, SciPy and pytest.

```sh
python -m pytest -q methods/ordered_absorption/test_absorption.py
```

[Scoped MCEG record](../../mceg/contracts/ordered_absorption.yaml)
