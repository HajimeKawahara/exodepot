# Choose one adjustment across several response models

Supply a list of whitened residual vectors e and response matrices X.
The baseline is x = 0. Every case has a gain in squared residual of
2 eᵀXx − ‖Xx‖². The method maximizes the smallest gain with common
finite box constraints and optional linear limits A x ≤ 1. Cases may
have different observation counts. Use separate columns with zeros in
other cases to let a nuisance parameter vary between them.

```python
from maximin import maximize

x, gains, upper = maximize([([1.], [[1.]]), ([1.], [[2.]])], [-2.], [1.])
assert abs(x[0]-2/3) < 1e-6 and upper-min(gains) < 1e-6
```

A constrained optimization proposes an adjustment. Clipping and scaling
back toward zero give a feasible point, with zero available as a fallback.
The minimum gain there is a lower bound. For an upper bound, linearize
each concave gain at that point. An LP chooses weights for a convex
combination of the tangent planes and nonnegative multipliers for
the linear constraints. Subtract the weighted violations and maximize
this affine function over the box. This inequality holds for any such
weights. The numerical gap measures unresolved optimization error.

Allow for floating-point error. Compare gain scales before using several
cases together. Check finite changes in the original model, especially
near an active constraint. This calculation gives no model probabilities
or uncertainty intervals.

Original implementation under the repository license. Requires NumPy
and SciPy. Run `python -m pytest -q test_maximin.py`.
