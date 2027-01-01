# Compare a longitude profile to a quadrature control

Does removing a particular pattern matter more than removing one
other direction per ring? Build two sets of linear contrasts on the
same surface. Refit the other parameters under each restriction.

```python
import numpy as np
from ring_quadrature import ring_quadrature

phi = np.tile(np.arange(12)*np.pi/6, 2)
labels = np.repeat([0, 1], 12)
a, b = ring_quadrature(labels, phi, [1., 0., 0., 0.5])
field = labels + np.cos(phi) + 0.5*np.sin(2*phi)
np.testing.assert_allclose(b @ field, 0., atol=1e-12)
```

Supply radians and successive cosine/sine coefficient pairs starting
at harmonic one. Replace each pair $(a,b)$ by $(-b,a)$ to produce a
control. A quarter cycle in each harmonic corresponds to a different
longitude shift for each order. On every ring subtract the sampled
means, normalize the profile and orthogonalize the control against
it. Return two matrices of shape (rings, pixels) in sorted label
order. Use equal pixel weights within each ring. Reject a missing
or unresolved direction, including an aliased harmonic pair.

For a centered field $q=Fz$, impose either $Aq=0$ or $Bq=0$ by
restricting $z$ to an orthonormal basis of the null space of $AF$
or $BF$. Check both ranks. Equal counts alone do not ensure equal
prior variance, response or predictive power. On sparse or irregular
rings orthogonalization can change the harmonic content.

See [ring_power](../ring_power) for measuring a profile on existing
maps. Developed for [DORAEX](https://github.com/HajimeKawahara/doraex)
under the [MIT license](../../LICENSE). Requires NumPy. Run
`python -m pytest -q methods/ring_quadrature` for the
[synthetic checks](../../mceg/contracts/ring_quadrature.yaml).
