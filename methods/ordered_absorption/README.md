# Saturated absorption with ordered optical depths

How large can a signed line measurement be if both the integrated optical
depth and the range of line centers are known? Maximize

    w · (1 − exp(−t))    with    t ≥ 0,  c · t ≤ B

If sample i is at least as close as j to every allowed center, require
tᵢ ≥ tⱼ. Positive mixtures of symmetric profiles decreasing away from
their centers obey this order. The converse need not hold.

```python
from methods.ordered_absorption.absorption import ordered_absorption

lo, hi = ordered_absorption([2, -1, 2], radius=0, budget=1.5)
assert abs(hi - 1.1804080208621) < 1e-12 and hi - lo < 1e-12
lo, hi = ordered_absorption([2, -1, 2], 0, 1.5, cost=[1, 4, 3])
assert abs(hi - 0.5129126454588) < 1e-12 and hi - lo < 1e-12
```

The wings force absorption in the negatively weighted center. Equal depths
give 3(1 − exp(−0.5)). Dropping the order gives 2.110534. Replacing
absorption by an [ordered fraction with sum ≤ B](../ordered_budget/) gives 1.5.
In the second call, raising all three depths by one costs 8. The common
depth is 1.5/8 and the response falls to 0.512913.

Use one odd uniform velocity grid centered on the allowed interval. Round
its half-width up to `radius` grid steps. For an integrated depth budget,
use the common grid spacing as `cost`. For a weighted integral, multiply
it by each sample's positive cost factor. By default every cell costs one.
Supply signed detector weights w after applying the
instrument transpose. Each output has the shape of the budget input.
Assume pure attenuation. Emission, unresolved
sampling and physical realizability require separate checks.

## Why projecting the weights works

Project the efficiency wᵢ/cᵢ onto the cone of nonnegative ordered vectors
using [least squares weighted by c](../ordered_projection/). Call this
projection r and set gᵢ = cᵢrᵢ. For any ordered absorption z, the projection
inequality gives (w − g) · z ≤ 0. Maximize g · z by
[allocating depth freely](../absorption_budget/) at costs c. At price p this gives
z = max(0, 1 − p/r), with zero at r = 0. This function preserves order,
ties and zeros. On a finite grid r ± εz therefore both belong to the cone
for sufficiently small ε. The same projection inequality now gives
(w − g) · z = 0. One projection works for every budget.

After any number of sweeps the projected weights are ordered, so z
is feasible. Evaluate it with the original w for a lower bound.
Every feasible depth is at most B/min(c). For an upper bound add to g · z the
[maximum of w − g over unit-height ordered profiles](../ordered_profiles/)
times 1 − exp(−B/min(c)). Increase `sweeps` if the gap is large. Bounds are
subject to roundoff, especially near ties and at extreme scales.

Derived in the first exodepot [Cleanup](../../README.md#cleanup).
MIT license. Run the independent constrained fits with NumPy, SciPy and pytest.

```sh
python -m pytest -q methods/ordered_absorption/test_absorption.py
```

[Scoped MCEG record](../../mceg/contracts/ordered_absorption.yaml)
