# Can a shared quadratic response meet all residual limits?

Use a candidate signed combination of outputs to certify a lower bound
on the maximum absolute residual on [−1, 1] in each dimension. The
interpolant has a constant, terms of degrees 1 and 2 on each axis and
selected products of those powers on pairs. Supply the origin, both
axis endpoints and four corners per selected interaction. Use tuples
of integers for the coordinates. Only the Python standard library is
required.

```python
from methods.section_floor.check import power_floor

samples = {(x,): (x+1, x-2) for x in (-1, 0, 1)}
assert power_floor(samples, (1, -1)) == 1.5
```

A signed combination divided by the sum of absolute weights has
absolute value bounded by the maximum absolute output. Use, for
example, the difference of positive and negative output prices from
[section_bound](../section_bound/README.md). For the resulting
polynomial subtract the absolute sum of nonconstant monomial
coefficients from the absolute constant. Each monomial has magnitude
at most one. This may be much looser than a floating point relaxation.
A bound at or below a threshold gives no decision.

Arithmetic is exact for the supplied numbers. A stored Python float
and a decimal string have different meanings. No bound on input
error, rounding before sampling, omitted interactions or interpolation
accuracy is supplied. The certificate concerns the given interpolant,
not the underlying simulator. Keep explicit weights and node values
for independent review. Run `python -m pytest -q methods/section_floor`.
Developed for exojax-escape under the MIT license.
[Method record](../../mceg/contracts/section_floor.yaml)
