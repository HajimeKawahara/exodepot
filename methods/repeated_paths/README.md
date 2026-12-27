# Repeated paths in discrete radiative transfer

How can a sweep reuse repeated chord lengths without averaging the
radiation field? For a fixed geometry, group the live segments by
(layer, length). Then group rays by their complete ordered list of
segments and the incident boundary conditions. Sum sample weights per
position on each path and whole-ray weights separately.

```python
from methods.repeated_paths.repeated import pack_paths

p = pack_paths([[0, 1], [0, 1]], [[1., 2.], [1., 2.]], [2, 2],
               [[1., 3.], [2., 1.]], [[1., 0.], [1., 0.]], [2., 5.])
assert list(p.sample) == [3., 4.] and list(p.weight) == [7.]
```

Use NumPy. Evaluate optical depth and transmission once per entry of
`p.layer` and `p.length` at each frequency. For ray r, take the slice
from `p.offset[r]` up to `p.offset[r+1]` of `p.segment` to recover
these entries in traversal order. Use the same slice of `p.sample` for
weighted local observables. Use `p.boundary[r]` for incident conditions
and `p.weight[r]` for weighted exit flux. Empty rays are allowed.

Only the weights may differ on combined rays. Include every ray-specific
input in the boundary key. The segment mapping assumes that coefficients
depend on the layer and length alone. It fails for directional Doppler
shifts unless the layer index already encodes direction. Rebuild after
a geometry change. Lengths and boundary keys use exact equality after
float64 conversion. Summation order can change rounding. This is useful
when many sweeps reuse the same paths.

Original NumPy implementation under the repository license. Run
`python -m pytest -q methods/repeated_paths` to compare both directions
of an absorbing, emitting toy atmosphere with an ungrouped sweep.
