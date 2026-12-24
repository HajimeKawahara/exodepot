# Shared velocity with uncertain line depths

Fit a continuous Doppler shift to several independent spectral lines. Each
line has one bounded amplitude. A discrete scan can move between adjacent
velocities when the target spectrum or the noise changes slightly.

For data y and template m(v) use the whitened inner products p = y·m and
n = m·m, with fixed additive terms already removed. Store each as an
array of shape (lines, samples). Use the same velocity units at every
sample. The grid contains the two ends and midpoint of each successive
interval, with shared endpoints. Intervals may differ in width.

```python
from methods.profiled_shift.peak import profiled_shift

v, scale, gain = profiled_shift(
    [-1., 0., 1.], [[0.8, 1., 1.2]], [[2., 1., 2.]], bounds=(0., 2.)
)
```

This example recovers v = 0.2 and scale = 1. The gain is the reduction
in squared error from a zero prediction. Use identical limits for a
fixed amplitude. Sum the inputs over lines first if the amplitude is
also shared. To compute a test score, freeze the shift and scales from
training and evaluate fresh data.

The method interpolates p and n quadratically. This is exact for a
linearly interpolated whitened template. Check intermediate samples
for nonlinear detector operations and refine the grid as needed.
On each segment the fitted amplitude is p/n clipped to the limits.
Split at all crossings of the bounds and compare endpoints and real
stationary points of the summed gain. Multiplication by squared
denominators gives a polynomial. Its degree and conditioning limit
the practical number of lines. Use a few well-scaled lines, positive
norms throughout and check close optima directly. This is a numerical
search, with no guarantee for nearly multiple roots or extreme scales.

Original NumPy implementation. Tests require SciPy and pytest.

```sh
python -m pytest -q methods/profiled_shift/test_peak.py
```

[Scoped MCEG record](../../mceg/contracts/profiled_shift.yaml)
