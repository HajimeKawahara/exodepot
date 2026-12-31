# Check a minimum of coupled quadratic responses

For a scalar diagnostic on a box, can a threshold be crossed between
grid points? Put each coordinate on [−1, 1]. Express the response as
a constant, terms in x and x² and **pair** products of these terms.
Higher interactions are outside this calculation. This is a separate
cross-check for a scalar result from [section_bound](../section_bound/README.md).

```python
from methods.quadratic_check.grid import lower_minimum

# 2 + x + y + x*y
r = lower_minimum([[1, 0], [1, 0]], {(0, 1): [[1, 0], [0, 0]]})
assert abs(2 + r["lower"] - 1.) < 1.e-10
```

Use k equal intervals on each axis. On the grid, add to each pair
any two functions of its endpoints and subtract the same functions
from the respective unary terms. The sum is unchanged. The sum of
the individual minima bounds the grid minimum from below. Choose
these functions with a sparse linear program and then recompute the
bound directly. Cycles can make it loose. See [pairwise consistency](https://people.csail.mit.edu/tommi/papers/SonGloJaa_NIPS08.pdf).

For x in [a,b], linear interpolation of x² exceeds x² by
(x−a)(b−x) ≤ 1/k². Telescope over coordinates, using positivity of
linear interpolation. Subtract the sum of the positive parts of the
maximum x² coefficients divided by k². The maximum for each coordinate
is a sum of one-variable maxima over its neighbors. The result bounds
the continuous minimum. The correction is zero for multilinear inputs.

This check uses floating point with NumPy and SciPy. Check the returned
grid bound against the solver objective and try more intervals near a
threshold. Input approximation and omitted interactions are unbounded.
Developed for exojax-escape, MIT license. Synthetic tests run from the
root with `python -m pytest -q methods/quadratic_check`.
[Method record](../../mceg/contracts/quadratic_check.yaml)
