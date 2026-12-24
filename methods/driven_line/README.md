# Distributed forcing of a stratified transmission line

Calculate the complex response to an internal current source in each
layer between passive loads. Use `lossy_line` for the input admittance
and separate loss channels under boundary forcing.

```python
from driven import driven

v, i, mean = driven([1+.1j, 2], [1, .9], [1, 2], [1, 1j], 1, 2)
```

For time dependence exp(−iωt), use V′ = i z I and I′ = i y V + s.
Per length, the power supplied is Re(s* V) for RMS phasors. Flux
Re(V I*) decreases through dissipation Im(z)|I|² + Im(y)|V|².
Use positive real parts and nonnegative imaginary parts of z and y.
The last axis indexes uniform layers. Drive many source profiles at
once by stacking them along preceding axes. By default the first axis
of each field holds its two faces. Pass fractional positions in `at`
to integrate other moments. The mean voltage is a complex layer average.

The solver matches V and I across faces in a banded system of traveling
waves. Referencing the waves to opposite faces avoids growing exponentials.
Shifting each amplitude by half the constant particular solution reduces
cancellation over short distances. Lossless resonances with reactive loads
can be singular. Check conservation and increase precision or change the
formulation near a pole.

Original NumPy and SciPy calculation under the repository license.
Run `python -m pytest -q test_driven.py` for independent trigonometric
propagation, quadrature, flux and limiting cases.
