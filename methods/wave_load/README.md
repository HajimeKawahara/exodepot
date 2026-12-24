# Two-sided driving of damped transverse waves

A source sheet between two passive layers delivers the same RMS speed
to both faces. How much total work and traction does a specified outgoing
flux on one side require? Include partial reflection and interference.

Use NumPy and the time convention exp(−iωt). For each side, list the
complex wavenumbers and real thicknesses in order away from the source.
In each slab the scalar field has continuous value and derivative at
the interfaces. The outward flux in normalized units is Im(u* u′), with
the star denoting complex conjugation. Its derivative is −Im(k²)|u|².
The function `load` propagates the complex admittance u′/(iu) backwards
and integrates dissipation forwards. Only decaying propagation factors
are needed. It returns the admittance at the driver, the absorbed flux
in each layer and the transmitted flux, all for unit input amplitude.

```python
from waves import drive, load

a, heat, transmitted = load([1+.02j, 2+.4j], [.5, 2.])
b, _, _ = load([3+.01j], [1.])
speed, power, traction = drive(a, b, 1.)
```

For physical impedances multiply admittances by the conversion factor
relating the flux to squared RMS speed before calling `drive`. Use the
same area convention for both sides. For example, for a parallel Alfvén
wave in Gaussian units the factor at the sheet is B²/(4πω). Use positive
real wavenumber and nonnegative imaginary part. Active layers, singular
terminations and mode conversion are outside scope. Check flux balance
for highly reflecting layers or extreme scales.

Original implementation of the scalar wave matching equations under the
repository license. Run `python -m pytest -q methods/wave_load/test_waves.py`.
The tests compare ordinary transfer matrices, an impedance transformer,
an opaque slab and a driven sheet.
