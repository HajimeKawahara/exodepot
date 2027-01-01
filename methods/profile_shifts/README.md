# Doppler profiles on a finite velocity grid

How can a rate calculation use a precomputed velocity table without
introducing a change in integrated line strength? Tabulate an isolated,
even line on a symmetric frequency quadrature at opposite velocity
nodes, including zero. Sample in the line frame at bin minus shift for
positive red shifts on an increasing red velocity grid.

```python
import numpy as np
from methods.profile_shifts.shifts import prepare

nodes = np.array([-2., 0., 2.])
x = np.arange(-4., 5.)
p = np.exp(-0.5 * (x - nodes[:, None])**2)
t = prepare(nodes, np.ones_like(x), p, [-1.2, 1.2])
i, f = t.lower, t.fraction[:, None]
line = (1 - f) * t.profiles[i] + f * t.profiles[i + 1]
np.testing.assert_allclose(line.sum(1), p[1].sum())
```

Use any leading batch axes for transitions and cells. The final axes
are velocity node and bin. The returned index and upper weight have
the shape of the requested shifts. They can be applied inside a sweep
without forming a ray by layer by frequency array. ExoJAX npgetix
supplies the indices and fractions. The right endpoint uses the final
interval at weight one. The frequency weights must include all bin
widths. Use the same velocity units throughout.

Reflect the two axes together and average opposite samples. An optional
even reference replaces the zero-velocity row by applying the same
additive correction at every node before area normalization. Use it
only to recover a compatible static convention. Check the input
symmetry, the correction and the returned multiplicative factors. A
large change calls for a wider window or a more accurate evaluation.
Each node has the static discrete area, so any linear interpolation
between neighboring nodes does too. This preserves neither an exact
centroid nor the full redistribution function. Check both resolutions.

The input bins must be symmetric even if the weights alone cannot
establish that. A genuinely asymmetric line, truncated blend or
direction-dependent incident radiation cannot be mirrored this way.
Treat incident intensities in their actual direction. For shared bins
sum all shifted opacities before doing transfer. See moving_line_overlap
for Gaussian inputs and profile_exchange for fixed cell profiles.

This NumPy and ExoJAX implementation comes from a moving-medium line
transfer calculation. Run python -m pytest -q methods/profile_shifts
from the repository root. The tests use synthetic samples.
