# Maxwellian collision rates

Convert a measured collision cross section into $\langle\sigma v\rangle$
over the tabulated energy range. For $x=E/(kT)$, integrate
$x\sigma(E)e^{-x}$ over $dx$ and multiply by the mean thermal speed.
Linear interpolation of **energy times cross section** permits analytic
interval weights. Series expansions handle narrow intervals.

```python
from methods.maxwellian_collision_rates.maxwell import rate_coefficient

k = rate_coefficient([0.2, 1., 10.], [0., 2e-16, 1e-16], [5000., 10000.], 9.10938e-31)
```

Use increasing incident energy in eV, cross section in cm², temperature
in K and reduced mass in kg. The result is in cm³/s. Set thresholds
explicitly and test a wider band. The integral assigns zero contribution
outside the table. Narrow resonances require resolved input samples.

Inspired by `low_quantum.mean` in the exojax-escape Hα experiments.
This implementation integrates each interpolated interval directly.

Run the [example tests](test_maxwell.py) from the repository root with NumPy and pytest.

```sh
python -m pytest -q methods/maxwellian_collision_rates/test_maxwell.py
```

[Scoped MCEG record](../../mceg/contracts/maxwellian_collision_rates.yaml)
