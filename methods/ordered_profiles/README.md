# Velocity ordered line profiles

How much can a signed spectral statistic grow if all emitting components
have centers in a known velocity interval? This solver permits any
nonnegative mixture of symmetric peaks that decrease away from their
centers. It relaxes those shapes to all profiles obeying the implied
pairwise order. There is no width or component count to fit.

```python
from order import ordered_profile

# Velocities from -2 to 2. Line centers lie between -1 and 1.
upper, profile = ordered_profile([1, 2, -4, 2, 1], 1)
assert upper == 4
assert profile.tolist() == [False, True, False, True, False]
```

Use an odd uniform grid centered on the allowed interval. Give the half
width in grid spacings, rounded up. Supply real weights on the last axis
after applying the transpose of any linear observation operator. Each row
has independent profile values between zero and one. Multiply the returned
maximum by a known amplitude ceiling and sum over independent rows.
For a shared profile, sum the weights first. The Boolean maximizer
certifies the relaxed optimum. It need not be realizable as a physical
spectrum. Check the grid and the background separately.

A point closer to both interval endpoints than another point is closer to
every allowed center. Use weak inequalities, including ties. Each level set
of an admissible profile obeys the order, so a binary optimum exists.
Each tail forms a prefix from its inner edge. A selected point forces the
whole interval between it and its reflection about the nearer endpoint.
For short prefixes, score each side separately with the negative central
weights it forces. Overlap fills the center and is covered by the full
center case. For a full center the two tail lengths can differ by at most
twice the radius. A sliding maximum gives linear time per row.

Original implementation using NumPy and SciPy. In floating point, rescale
extreme weights and check near ties independently. Compare small grids to
a direct linear program with one constraint per ordered pair.

```sh
python -m pytest -q methods/ordered_profiles/test_order.py
```

[Scoped MCEG record](../../mceg/contracts/ordered_profiles.yaml)
