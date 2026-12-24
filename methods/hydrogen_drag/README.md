# Heating by neutral hydrogen drifting relative to protons

Compute ion-neutral frictional heating or the largest relative speed
that a prescribed local cooling rate can offset. The code takes a
common kinetic temperature in K, number densities in cm⁻³, a relative
speed magnitude in km/s and power per volume in erg cm⁻³ s⁻¹.
Inputs broadcast with NumPy.

```python
from drag import drag_heat, speed_limit

loss = drag_heat(6000., 4e10, 1e9, 10.)
v = speed_limit(6000., 4e10, 1e9, loss)
assert abs(v - 10.) < 1e-10
```

I used [Pinto & Galli (2008), Table 2 and Eq. 37](https://arxiv.org/pdf/0804.2856#page=11)
for H⁺ and H and took equal particle masses. Multiply the momentum
transfer coefficient by the reduced mass, both densities and the
squared drift speed. The coefficient increases with speed so the
inverse is unique for positive densities. Dropping either term in the
effective squared speed gives an upper bracket. The inversion bisects
the smaller bracket.

The empirical fit uses an effective speed of at least 1 km/s. The
inverse requires this even at zero drift. The fit has roughly 20%
accuracy in its stated range. Other collision partners, a thermal
equation and a source of the drift are outside this method. Local
balance assumes no other energy sink. Use ordinary physical scales
so the products remain representable.

Original implementation under the repository license. Run
`python -m pytest -q test_drag.py` in this directory with NumPy,
SciPy and pytest.
