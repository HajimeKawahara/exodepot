# Tabulated Stark profiles

Interpolate a supplied Stark-broadened line profile with a thermal core.
`stark_profile` expects positive values on temperature, electron density
and absolute offset in **thermal standard deviations**. Supply the target
thermal width. The table needs the same convention at its own temperatures.

Interpolate log profile against squared offset, normalize each corner,
then mix linearly in log temperature and log density. To add an independent
Gaussian spread, convolve the departure from a thermal Gaussian and
restore the Gaussian with both variances added once.

The result is a density per velocity on an odd, symmetric, uniform grid.
Its rectangular sum times the step is one on that grid. Widen and refine
the grid to test the wings. There is no extrapolation. Asymmetric profiles
and tables without thermal broadening need a different treatment.

This compact variant of `stark.shape` and `stark.correction` in the
exojax-escape Hα experiments ships synthetic fixtures only. Accuracy
for a particular hydrogen line requires its own table and comparison.

Run the [example tests](test_stark.py) from the repository root with NumPy and pytest.

```sh
python -m pytest -q methods/stark_profiles/test_stark.py
```

[Scoped MCEG record](../../mceg/contracts/stark_profiles.yaml)
