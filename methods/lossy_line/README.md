# Dissipative transmission lines with two loss channels

Compute the mean square amplitudes inside each layer, including coherent
reflection. Applications include waves with both series resistance and
shunt conductance. Use `wave_load` for a scalar Helmholtz equation with
continuous field derivative. Here the two continuous variables are V and I.

```python
from line import response

r = response([1+.15j, 1.2], [2., .8+.1j], [1., 2.], end=.6)
balance = r.admittance.real - sum(r.series+r.shunt) - r.transmitted
```

Use exp(−iωt) and RMS complex amplitudes. Define z and y per length by
V′ = i z I and I′ = i y V. The flux Re(V I*) loses Im(z)|I|² + Im(y)|V|²
per unit length. Both coefficients must have positive real parts and
nonnegative imaginary parts. The returned input admittance is for unit
voltage. Divide all powers and mean squares by its real part to normalize
to net unit power when this is positive.

The forward wavenumber is √(zy) with characteristic admittance y/√(zy).
The backward recursion uses only decaying factors. Integrating even and
odd wave combinations retains interference at an almost perfect reflector.
A lossless resonator near a pole or extreme ratios can require higher
precision. The solution assumes a steady frequency and constant parameters
in each layer.

Original NumPy calculation under the repository license. Run
`python -m pytest -q test_line.py`. The independent reference propagates
trigonometric functions from the end and integrates by Gaussian quadrature.
