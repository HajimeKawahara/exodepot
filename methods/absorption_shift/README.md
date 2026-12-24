# Shifted absorption under a quadratic velocity budget

How much can independent layer velocities change a weighted transit depth
when the sum of squared speeds times prescribed costs is bounded?
This NumPy method allows saturation, signed detector weights and
arbitrary velocity mixtures. It bounds a response, with no inference
of a particular velocity pattern.

Use a uniform grid. For each layer supply the optical depth profile,
interpolate its square root linearly and zero extend the samples.
Offsets and spacing must share units. A layer at additional velocity u
pays cost times u². Split layers in any proportions by dividing both
depth and cost in the same proportions. Include a ray's area in its
cost and in its detector weights. Include bin widths in weights if
approximating an integral.

```python
import numpy as np
from shift import shift_efficiency, absorption_bound

layers = np.array([[0., 1., 2., 1., 0.], [0., 0., 1., 2., 0.]])
eta = shift_efficiency(layers, 1., [1., 2.]).max()
limit = absorption_bound(layers.sum(0), [0., 1., 0., -1., 0.], eta, [0., 1.])
```

The rest input is the total optical depth before additional motion.
Fixed offsets are allowed. The squared norm of the change of one
square root is bounded by u² times the squared norm of its first
differences divided by spacing squared. This follows by splitting a
translation at grid crossings and applying the triangle inequality.
At each velocity the square root of the total depth is the Euclidean
norm of the individual square roots. Its change therefore satisfies
the same squared norm bound summed over layers, at most the ray cost
times its maximum efficiency.

Absorption as a function of this norm r is 1 − exp(−r²). The derivative
is largest at r = 1/√2. Bound the signal gain by the smaller of its
remaining range and a linear bound using the maximum derivative in
the improving direction. The code maximizes these clipped bounds
over a single ball by saturating entries in order of cost.

Fixed populations, source-free attenuation and a linear measurement
are assumed. The limit can be loose and depends on spectral sampling,
tails and the specified costs. Use floating point scales that resolve
both the squared differences and the budgets. Check with
`python -m pytest -q test_shift.py` in this directory.
Original derivation and implementation under the repository license.
