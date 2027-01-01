# Compare a band spanning several latitude rings

Tested with [ring_coverage](../README.md) at
`41b34fbe65560926b7a7e22798a745898ef254a4`. The
[original checks](../../../mceg/contracts/ring_coverage.yaml) cover
three individual profiles. Here each profile averages several rings
at a common longitude before testing the two inequalities. A low
band can use the same test by negating all three profiles.

For piecewise linear interpolation, retain the union of all native
longitude knots in radians. An average of linear segments is linear
between those knots. Give each ring weight proportional to its pixel
count for equal-area cells. Use the appropriate area weights on
other grids. The example uses a single map with distinct longitudes
within each ring.

A check against the arithmetic mean failed on nearly uniform grids.
For a periodic linear profile the weight of sample $i$ in the angular
mean is $(d_{i-1}+d_i)/(4\pi)$, where $d_i$ is the forward angular
gap. The arithmetic mean can differ even for a small coordinate
rounding error. Keep the actual spacings for the integral check.

Run this synthetic example from the method directory with NumPy.

```python
import numpy as np
from ring_coverage import coverage

turn = 2*np.pi


def band(angles, fields):
    grid = np.unique(np.concatenate(angles) % turn)
    rows = [np.interp(grid, x, y, period=turn)
            for x, y in zip(angles, fields, strict=True)]
    return grid, np.average(rows, axis=0, weights=[len(x) for x in angles])


for shift in (0., 1.e-6, .2):
    x = np.arange(4)*turn/4
    y = x+turn/8
    x[-1] += shift
    grid, signal = band([x, y], [[1., 0., 0., 0.], np.zeros(4)])
    gap = np.diff(np.r_[grid, grid[0]+turn])
    mean = (signal+np.roll(signal, -1)) @ gap/(2*turn)
    np.testing.assert_allclose(mean, .125-shift/(4*turn), rtol=0, atol=1.e-13)
    flat = np.zeros(4)
    f, g, low = coverage([grid, x, y], [signal, flat, flat])
    np.testing.assert_allclose([f, g, low],
                               [.5-shift/turn, .5+shift/turn, 0.],
                               rtol=0, atol=1.e-13)
```

The example checks the integral, covered fraction and gap against
the analytic triangle at three spacings. A band comparison alone
does not determine continuity at each individual latitude.
