# Outgoing modes of a coupled wave stack

Does a layered medium support a nonzero wave with zero incoming amplitude?
A direct product of transfer matrices may overflow. At a pole the forced
scattering matrix itself can diverge.

Given successive invertible steps in the [forward, backward] basis, propagate
the left and right outgoing subspaces to one face using QR. The smallest
singular value of the concatenated orthonormal bases is zero at a match.
The two fields have a common scale with peak face norm one. They describe
a candidate mode only if the two values at the joining face agree.

```python
from matching import match

m = match([[[0, 1], [1, 0]]])
assert m.mismatch < 1e-12
```

The analytic boundary determinant for analytic steps is the determinant
of the backward block of the full transfer. Multiply the determinant of
the joining matrix (right columns first), all triangular QR determinants
and the determinants of the steps to the right of the cut. This restores
the phase and amplitude discarded by the QR basis changes. Use
`m.phase * exp(m.logabs)` if representable. An exact zero has phase zero
and log magnitude minus infinity. The mismatch alone is nonanalytic.

This is a discrete variant of [subspace shooting](https://arxiv.org/abs/math/0508020).
Compare [block scattering](../block_scattering) away from poles. Check cut
dependence, step size, nullity and boundary conditions independently. Use
well-conditioned steps and a consistent basis. The field reconstruction
can lose weak components. A multiple mode returns one singular vector.
No search contour, root selection or stability conclusion is supplied.

Original NumPy implementation under the repository license. From this
directory run `python -m pytest -q test_matching.py` to check determinants,
field propagation, a synthetic pole, large dynamic range and input errors.
