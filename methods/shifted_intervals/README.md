# Signed detector bounds for translated spectra

Prepare lower and upper spectra as matrices with one row per template.
Templates and detector weights share a uniform grid spacing. The kernel
can include the adjoint of the instrument. Offset j samples the template
at j + i for weight i, so a positive redshift decreases j on a wavelength
grid. Use grid steps for offsets.

```python
from intervals import interval_scores, peak_inside

f = [[2, 3, 1, 2], [3, 4, 2, 3]]
score = interval_scores(f, f)
peaks = peak_inside(score([1, -1]), [0, 1], [2, 1.5])
```

The valid FFT correlations use the upper spectrum for positive weights
and the lower for negative weights. Combine rows with any nonnegative
matrix before maximizing to constrain a mixture to one shift. Sum peaks
after maximizing to allow independent shifts. Repeat with negated weights
to obtain a lower bound after negating the result.

For linear interpolation the maximum of the bound is at a knot or an
endpoint. Neighboring samples can share uncertain indices between knots,
so the bound can overestimate the attainable response. The result also
depends on grid resolution and FFT roundoff. It is exact up to roundoff
for linearly interpolated known templates. For small irregular grids and
a shared cubic shift see [shifted_spectra](../shifted_spectra/README.md).

Run `python -m pytest -q methods/shifted_intervals/test_intervals.py` with
NumPy, SciPy and pytest. The [record](../../mceg/contracts/shifted_intervals.yaml)
covers synthetic templates, mixtures and fractional limits.
