# Nodal precession in the transit frame

How do an impact parameter and a Doppler shadow move together under
precession? Use a fixed right-handed sky, with the observer on +z.
Give both unit angular momenta in that frame. Supply the cumulative
right-handed angle of the orbit normal about the stellar spin in radians.
There is no time law in the function.

```python
import numpy as np
from methods.nodal_projection.nodal import project

s = np.array([-.48, .64, .6])
n = np.array([0., .96, .28])
a = 4.0  # semimajor axis over equatorial radius
view = project(s, n, a, [-.03, 0., .03])
```

For a circular orbit at orbital phase angle `f` from inferior conjunction,
the planet is at `(a sin f, -b cos f)` in the instantaneous transit frame.
Multiply by `view.frame` to obtain the fixed sky coordinates. Here
`b = view.impact` is signed. With `l = view.obliquity`, the stellar spin
projects along `(sin l, cos l)` in transit coordinates. The receding
velocity at the planet center for rigid rotation in units of projected
equatorial speed is `a cos l sin f + b sin l cos f`. This does not
integrate a finite occultor or check visibility. The obliquity is
wrapped to the atan2 interval and is undefined for a pole along z.
Unwrap continuous paths before differencing.

Use a consistent pole convention and a separate dynamical model for the
angle. The vector rotation preserves the true spin-orbit angle. For
observational context and a different angular convention see
[Stephan et al. (2022)](https://arxiv.org/abs/2203.02546).
Run `python -m pytest -q methods/nodal_projection`. Tests use synthetic
directions, SciPy rotations and a signed shadow check.
