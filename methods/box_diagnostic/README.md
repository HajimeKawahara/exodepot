# Bounds on a linear diagnostic at a required fit quality

How small can a weighted sum of latent variables be within a specified
residual budget? For example, constrain the difference between the mean
sources of two regions in a fixed linear transfer model. Supply the
whitened design A and measurements y, subtracting any fixed baseline
from the data. With linear diagnostic c, find the minimum of cᵀx over

    lower ≤ x ≤ upper,      ||y − A x||² ≤ max_error.

```python
from methods.box_diagnostic.extrema import minimum
lo, hi, x = minimum([[1., 1.]], [1.5], [2., 1.], 0., 1., .01)
assert abs(hi - 1.8) < 1.e-7
```

The outputs are a lower bound, a feasible value and its witness. For
a maximum negate the weights and reverse and negate the bounds. A
bounded least squares solve supplies an initial point. A local search
and a segment back to that point supply the witness. The solver can
return a wide bracket if the optimization stalls. Inspect its width.

Let e be the squared error at the witness and g = 2 Aᵀ(y−Ax).
For any nonnegative multiplier p and feasible u, convexity implies

    cᵀu ≥ cᵀx + p(e−max_error) + (c−p g)ᵀ(u−x).

Minimize the right hand side over the box and maximize that bound in p.
It suffices to check zero and positive finite sign changes cᵢ/gᵢ. For a
feasible witness the bound cannot increase forever. This check works
with correlated or rank-deficient columns and does not rely on a success
flag from the optimizer.

Use moderate scales in float64, finite boxes of positive width and a
residual allowance with slack at the best fit. No interval arithmetic
or statistical coverage guarantee is supplied. The measurements, box
and error tolerance must be justified separately.

Run `python -m pytest -q methods/box_diagnostic/test_extrema.py`.
[Scoped MCEG record](../../mceg/contracts/box_diagnostic.yaml)
