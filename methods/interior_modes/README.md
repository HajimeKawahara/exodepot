# Interior modes of a layered waveguide

Recover the complex amplitudes inside each layer of a scattering problem,
including evanescent channels. For exterior fields and the boundary
determinant see [block scattering](../block_scattering).

```python
from interior import interior

forward, backward = interior([[[1., .1], [.2, 1.]]],
                             [[.5], [.25]], [[2.], [0.]])
assert abs(backward[0, 0, 0] + .2) < 1e-12
```

Each interface matrix maps the field on the left to the field on the
right in forward, backward order. Each layer uses the same complex
one-way factor in both directions for each channel. Supply incident
amplitudes from the left and right in each column. See the docstring
for dimensions.

Start with the right incident field. Eliminate successive interfaces
to express the reflected field at each layer's right face as an affine
function of its forward field at the left face. Back-substitute from
the left. To sample either component inside a layer multiply the returned
amplitude by the partial propagator from its own incident face. Keep
the original wavenumber for that step to avoid phase ambiguity.

Propagation may underflow to zero. Interface matrices and intermediate
pivots must be well conditioned. Check continuity near resonances.
Power and dissipation require problem-specific normalizations.

Original NumPy implementation under the repository license. Run
`python -m pytest -q test_interior.py` for short direct products,
an opaque middle layer and boundary checks.
