# Visible longitude modes of a rotating sphere

How does latitude affect each harmonic of a passive tracer seen from a
fixed inclination? For a rigid sphere let the central meridian be `ell`,
the surface longitude be `phi` and the colatitude be `theta`, in radians.
For `alpha = phi - ell`, set `mu = a + b cos(alpha)` with
`a = cos(theta) cos(i)` and `b = sin(theta) sin(i)`. The visibility is
`max(mu, 0) [1 - u (1-mu) - v (1-mu)^2]`.

`visibility` returns the mean of this weight times `cos(m alpha)` over
one turn for m from zero to the requested order. It starts with the
Fourier integral over the visible arc and multiplies by mu up to three
times using the cosine product identity.

```python
import numpy as np
from visible_modes import visibility

theta = np.array([np.pi/2, np.pi/3])
phi = np.array([0., 1.2])
area = np.array([0.1, 0.2])
field = np.array([-1., 1.])
k = visibility(theta, 1.1, 2, limb=(.6, .1))
z = (field*area) @ (k * np.exp(1j*phi[:, None]*np.arange(3)))
# The disk sum through m=2 at central meridian ell
ell = .3
value = z[0].real + 2*np.real(z[1:] @ np.exp(-1j*ell*np.arange(1, 3)))
```

For a relative signal, divide by `area @ k[:, 0]` if positive. Dividing
by the instantaneous visible area instead mixes harmonics. Keep the
factor of two only for positive m. The formula integrates point elements
in phase. Check the spatial sampling and limb law separately.

Viewed from either pole, the signal is constant. For an element visible
throughout a rotation, the weight is a polynomial in `cos(alpha)` of
degree at most three. Harmonics above three vanish exactly. Without limb
darkening even the second harmonic vanishes. Partial visibility can
generate higher harmonics.

For visibility over less than 5% of a turn, subtracting nearly equal
moments can change the sign of the mean. Use the half-angle identity
from [stellar cone geometry](../stellar_cone/) to evaluate
`mu = (a+b) - 2*b*sin(alpha/2)**2` on the short arc. A 12-point
Gauss–Legendre rule integrates from the center to the limb while
`m*alpha` stays within π. Faster oscillations retain the recurrence
and can still lose precision. Geometry is unresolved when `a+b` itself
is dominated by roundoff.

A projected log pressure is a map diagnostic. Predicting spectral lines
requires the local intensity and velocity.

Run `python -m pytest -q methods/visible_modes` from the repository root.
The [numerical checks](../../mceg/contracts/visible_modes.yaml) use NumPy.
