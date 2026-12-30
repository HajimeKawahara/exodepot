# Orienting rays through two hemispheres

Use this rule for a spherical medium split by one plane through its center.
The two radial profiles can be different. Average any function of the
sequence of regions and lengths on a straight ray. For example, a beam
can be attenuated on both sides of a day–night boundary. For the path
through individual shells use the projections with `methods/zoned_shells`.
The separate `methods/stellar_cone` can supply polar angles for a uniform
extended source.

```python
import numpy as np
from methods.hemisphere_chords.chords import hemisphere_chords

b = np.array([0.3, 0.9])
end = np.sqrt(1 - b**2)
p, u, w = hemisphere_chords(b, -end, end, order=16, cosine=0.8)
z = end[:, None]
# Both sides have constant opacity per length. The ray runs from -z to z.
positive = z - np.clip(-p / u, -z, z)
transmission = (w * np.exp(-0.1 * positive - 0.7 * (2*z - positive))).sum(1)
```

Use one length unit throughout. A point at signed distance `z` from
closest approach is on the positive side when `p + u*z > 0`. For an
isotropic average omit `cosine`. The projected axis angle is then uniform
in the ray plane. For a fixed forward cosine, azimuth is uniform around
the ray. In each case the rule assigns the exact probability to each
constant-sign region and uses Gauss–Legendre nodes only on the interval
where a crossing occurs. Their weights include this probability. Ignore
zero weights. For general directions include the cases `u < 0` and
`u == 0` when computing a one-sided length.

A representative direction preserves signs and crossing distances only.
The rule does not average separate angular dependence such as a projected
velocity. Check order convergence for sharp opacity gradients. Impacts
must be positive. Resolve near-zero widths with care at machine precision.

Derived from plane geometry. Python and NumPy under the repository license.
Run `python -m pytest -q methods/hemisphere_chords/test_chords.py` from
the root. The analytic and azimuth checks also use SciPy.
