# Radial force from photons along a chord

In spherical transfer the radial direction changes even along one straight
ray. A very opaque cell deposits incoming momentum near the entrance.
For a tangent chord, equal losses on opposite beams can both push inward.

```python
from radial import chord, radial_loss

g = chord(1, -0.4, 0.6)
value, error = radial_loss(g, 3, 0.2, -0.1)
```

Pass the impact parameter and the two increasing coordinates along the
ray, with zero at closest approach. Use the same length unit throughout.
Pass the optical depth and signed incoming minus outgoing intensity for
each beam in a uniform segment. Forward travels to increasing coordinate.
Use equal angular weights for the pair. Multiply value and error by the
projected area, solid angle and frequency weights and divide by c to get
force and its absolute geometric error. Sum absolute errors. Geometry
can be reused over frequency. Split long segments to reduce the error.

Let u run from 0 to 1 on the forward segment. With constant extinction
and emissivity, signed loss per unit u is proportional to exp(−τu).
For the reverse beam replace u by 1 − u and reverse the projection.
The routine integrates the quadratic matching both endpoint cosines and
the exact mean cosine, equal to the radius increment divided by length.

To see the error, subtract linear interpolation of the radial cosine.
The remainder divided by u(1 − u) is a signed second divided difference.
Its derivative is bounded by the largest absolute third derivative of
the cosine divided by 6. This follows by integrating the third derivative
times a barycentric coordinate over the unit simplex. Matching the mean
replaces this divided difference by its average with density 6u(1 − u).
The mean absolute distance from any fixed u is at most 1/2. For segment
length L and minimum radius R, differentiating x / hypot(b, x) gives a
third derivative in u bounded by 3(L/R)³. The error is therefore at most
(L/R)³ u(1 − u)/4. Average against the two exponential loss profiles.

For the pressure difference in a spherical shell, use
`chord(b, left, right, column=True)`. This also divides the projected
loss by the squared local radius. Integrate over the same rays, divide
by c and divide by the solid angle occupied by the material at the
center of the sphere. This last division converts a spherical integral
to a column average. Use consistent area and radius units.

The projection in this case is x/r³. Its segment average is the ordinary
mean cosine divided by the product of endpoint radii. Its third derivative
in x is (−9 + 90y − 105y²)/r⁵ with y = x²/r², bounded by 24/R⁵ in
magnitude. The geometric error bound is multiplied by 8/R².

The bound excludes roundoff, ray sampling and errors in the transfer
inputs. For optically thin segments compute both signed losses directly
with a stable exponential difference. The method assumes neither an
opacity variation nor a velocity gradient inside a segment.

The routine uses the Python standard library. Run
`python -m pytest -q test_radial.py` with SciPy and pytest.
