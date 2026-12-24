# Bounding a mixture with translated reference profiles

Different lines can have different wings, so their pointwise opacity
ratio can become large even for nearly identical line cores. Can a
ceiling on one optical depth constrain the other for an unknown mixture
of velocities, temperatures and densities?

`profile_envelope(a, b, offsets, half_width)` returns nonnegative weights
$w_s$ such that each component $k$ obeys

$$
b_k(u) \le \sum_s w_s [a_k(u-s)+a_k(u+s)]/2
$$

at every integer offset $|u|$ up to `half_width`. The target can be signed.
Rows in both arrays refer to the same components. Use a common uniform
velocity grid with an odd number of samples and enough padding for every
shift. Offsets are integer grid steps starting at zero.

After translating each pair by the same integer velocity and adding the
pairs with any nonnegative coefficients, the inequality still holds.
If the mixed reference is at most $T$ at **all** required shifts, the
mixed target is at most $T\sum_s w_s$. Every contributing component must
remain inside the comparison window when evaluated relative to its center.

```python
import numpy as np
from envelope import profile_envelope

x = np.arange(-80, 81)
a = np.exp(-0.5 * (x / 7)**2)[None, :]
b = (7 / 9) * np.exp(-0.5 * (x / 9)**2)[None, :]
w = profile_envelope(a, b - a, np.arange(21), 60)
print(w.sum())
```

Here the target is a profile difference. If the second line has
component ratios at most $q$, its mixed optical depth is bounded by $q$
times the reference depth plus $qT\sum_s w_s$. Reverse the difference to
obtain a lower bound with a minimum ratio. For nonnegative depth,
fractional absorption changes by at most the change in optical depth.
See also [paired absorption bounds](../paired_line_bounds).

The linear program minimizes the weight sum over a growing set of
constraints. It caps large scaled coefficients at $10^8$ and rescales
the weights to check coverage on the full input grid. The result can be
conservative. Check the inequality directly for extreme dynamic ranges.
There is no certificate between grid points or outside the supplied
component family. For unresolved shifts, a nonnegative interpolation
on the common grid preserves the mixture argument.

Developed for line broadening checks in the exojax-escape experiments.
MIT license. Requires NumPy and SciPy. Run the synthetic tests from the
repository root.

```sh
python -m pytest -q methods/profile_envelope/test_envelope.py
```

[Scoped MCEG record](../../mceg/contracts/profile_envelope.yaml)
