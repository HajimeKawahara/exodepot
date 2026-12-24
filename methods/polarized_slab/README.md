# Dichroism and dispersion in a uniform slab

How much unpolarized light reaches a detector that measures only Stokes I?
`slab_loss` evaluates one minus the I,I entry of the exponential of
the negative integrated [Stokes propagation matrix](https://arxiv.org/pdf/1803.10945#page=1).
For a constant scalar source S with emission K(S,0,0,0)ᵀ, the emerging
intensity is I₀ + (S − I₀) loss. The incident light is unpolarized.

```python
from polar import slab_loss, triplet_loss

loss = slab_loss(1.0, [0.1, 0.0, 0.2], [0.0, 0.1, 0.0])
line = triplet_loss(1.0, 2.0 + 0.1j, 0.1 - 0.2j, 0.6)
```

Use dimensionless depths. The scalar depth must be at least the norm
of the dichroism. Pass a real viewing cosine in [−1,1] for the normal
Zeeman triplet. For each component use the unsplit integrated depth
times its own shifted profile and dispersion with the same normalization.
For Gaussian standard deviation s, use the real and imaginary parts of
the Faddeeva function divided by s√(2π). A longitudinal field gives two
independently attenuated beams. A scalar exponential of the mean opacity
can overestimate the depth of a saturated line.

Let A be the propagation matrix minus its diagonal. Put a = η·η,
b = ρ·ρ and c = η·ρ. The I,I entries of odd powers vanish. The even
entries Pₙ = (A²ⁿ)₀₀ start with 1 and a. Cayley-Hamilton gives
Pₙ = (a − b)Pₙ₋₁ + c²Pₙ₋₂. Use the short exponential series near
repeated roots and otherwise sum the two modes with scaled exponentials.
No diagonalization is needed. The result is differentiable with JAX.
Use float64 for weak signals. Inputs are assumed physical. There is no
range validation, arbitrary polarized boundary or depth variation.
Multiplying the scalar transmissions of successive slabs generally
loses the polarization state.

Use JAX, NumPy, SciPy and pytest. Run
`python -m pytest -q test_polar.py` for a check against independent 4 by 4
matrix exponentials, limiting fields and differentiation.
