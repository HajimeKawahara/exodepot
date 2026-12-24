# Passive termination and selective absorption

How much incoming power can a stack of dissipative slabs deliver to a
specified set of layers if the final reflector is completely unknown?
Allow coherent interference. Use `wave_load` for a prescribed termination.

```python
from termination import maximum

fraction = maximum([1+.03j, 2+.5j], [.8, 1.], [0., 1.])
```

For exp(−iωt), solve u″ + k²u = 0 with continuous u, u′. Flux is Im(u* u′),
where * denotes conjugation. Its loss per unit length is Im(k²)|u|².
Give lengths and wavenumbers in reciprocal units, in propagation order.
Each weight credits a fraction of the local dissipation. The denominator
is net power entering the first layer after reflection.

To see why a lossless end suffices, choose real positive reference
admittances outside the stack. Fix the incoming wave on the left to unit
flux. For arbitrary incoming amplitude t on the right the outgoing
amplitudes are affine in t. Passivity requires |t|² ≤ |a + bt|² on the
right. This is a disk since the lossy stack has |b| < 1. For any target
ratio λ ≥ 0, weighted dissipation minus λ times net input is convex in t.
The loss term is a positive quadratic form and the net input is one minus
a squared amplitude. The maximum occurs on the disk boundary.

Zero flux at the end means the terminal data (u, u′) are real up to a
common phase. Propagate two such basis states backward and integrate
each layer exactly in this basis. A symmetric generalized eigenvalue
gives the highest ratio. Exponential rescaling avoids growing waves.
The bound is pointwise in frequency. A single physical reflector may
fail to realize the optimum at multiple frequencies. Strong contrast,
near singular metrics and very large phase arguments can lose precision.

Original NumPy calculation under the repository license. Run
`python -m pytest -q test_termination.py` for a direct phase scan,
dissipative loads, subdivision and extreme attenuation.
