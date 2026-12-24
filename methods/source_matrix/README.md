# Source response matrix along a ray

Recover how each region contributes to the emergent spectrum at fixed
extinction. A region can occur more than once along the ray. Each
segment can have its own continuum, profile and relative line strength.
For example, in mixed line and continuum transfer take the offset to be
continuum emissivity divided by total extinction. Set the scale to line
extinction divided by total extinction. The unknowns are the line
source functions of the regions.

```python
from methods.source_matrix.matrix import source_matrix
import numpy as np

depth = np.array([[.2, .1], [.7, .1], [.1, .4]])
base, response = source_matrix(depth, depth*0., np.ones_like(depth),
                               np.ones(2), [0, 1, 0], 2)
spectrum = base + np.array([.6, 1.5]) @ response
```

Use observer-first segments and optical depth along each segment
for mu = 1. For a plane atmosphere with vertical depth use a positive
direction cosine. The baseline includes the surface. The response is
group by frequency. Use vmap for batches and mark groups static for JIT.
Set `JAX_ENABLE_X64=true` for the tested precision.

ExoJAX integrates the formal solution at fixed source. Different
frequencies do not mix along the path. Temporarily give every frequency
its own group coefficients and differentiate the sum of emerging
intensities. The gradient recovers the entire matrix with one reverse
pass. This avoids a full Jacobian over all pairs of frequencies.
Instrument convolution or ray Doppler shifts can be applied after
evaluating the matrix. Changing the source may also change the opacity
or populations in a physical model. Those changes require a new solve.

Run `python -m pytest -q methods/source_matrix/test_matrix.py`.
[Scoped MCEG record](../../mceg/contracts/source_matrix.yaml)
