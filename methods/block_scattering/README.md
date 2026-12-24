# Coupled channels through a sequence of transfer steps

Compute reflection and transmission between two faces of a layered
system. Useful for multimode waves whose transfer product would
overflow in an evanescent region. See also [scattering in stratified
media](https://www.jpier.org/issues/volume.html?paper=23041602).

```python
from cascade import cascade

s, phase, logabs = cascade([[[1., .5], [.2, 1.]], [[1., .2], [.1, 1.]]])
```

Use the same number of forward and backward channels. Supply transfer
steps from left to right with the forward channels first at both faces.
Use consistent normalizations at adjacent faces. The output sends
incident waves at left and right to **outgoing waves at right and left**.
Use flux-normalized channels to interpret singular values as amplitude
gains. Leading batch dimensions are optional.

Eliminating the backward field after each step gives a block scattering
recursion. The backward block of the full transfer matrix factors into
the successive elimination pivots. Their determinants give a phase and
log magnitude without forming the product. They can help track zeros
of a boundary determinant on a contour. Check phase resolution and
analyticity independently.

Each step and pivot must be well conditioned. Subdivide large steps.
A singular intermediate boundary problem can break the recursion
even with a regular final one. Very small transmitted fields can
underflow. Monitor conditioning near a resonance.

Original NumPy implementation under the repository license. Run
`python -m pytest -q test_cascade.py`. Tests compare all channels and
the determinant against short direct products and verify a lossless
barrier beyond the dynamic range of the direct product.
