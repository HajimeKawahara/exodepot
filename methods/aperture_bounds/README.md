# Bound a normalized spectral residual

Compare a projected data vector with a prediction using a fixed template,
including signed templates and differently weighted visits. Use
`block(template, observed, model)` on arrays *after* masking and projection.
Pass the resulting summaries and fixed positive weights to
`absolute_bounds([(b1, w1), (b2, w2)])`. The score is

```text
abs(sum w u (y - m)) / sqrt(sum w u^2)
```

Here u denotes the template, y the data, and m the model. A weight such as
`1 / Fraction(sigma)**2` is shared by the pixels of one block. A block can
use its own binary grid. Choose fewer fractional bits for larger inputs.
A weak template may require rescaling before use.

For binary64 inputs scaled exactly by a positive power of two to magnitude
below 2^51, round to the nearest integer. Each scaled value, including either
adjacent binary64 input, is within one grid unit of that integer. The
distance to the nearest integer is at most half a unit and the adjacent gap
is at most half a unit. In grid units this gives absolute errors bounded by
1 for u and 2 for the residual r. Summing over n pixels, the cross product
error is at most 2 ||u||₁ + ||r||₁ + 2 n and the power error is at most
2 ||u||₁ + n, using the quantized vectors. Products use Python integers.
The final ratio uses rational arithmetic, monotonicity and integer square roots.

Bounds cover these final input rounding steps and the stated functional.
They do not cover calibration, earlier numerical operations, model error or
measurement uncertainty. Absolute values are taken after combining visits.
Check actual sensitivity separately. Evidence uses synthetic arrays only.

Run `python -m pytest -q methods/aperture_bounds` with NumPy and pytest.
Original method from exojax-escape, MIT.
