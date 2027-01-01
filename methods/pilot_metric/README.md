# Check a fixed mass for Hamiltonian sampling

A NUTS pilot may stay in a region with a broad likelihood while a
starting solution lies near a sharp calibration boundary. Check local
curvature at both. Give a point zero weight to test how a fixed metric
chosen elsewhere behaves there.

Use symmetric positive definite local **precisions** in one coordinate
system. Include the prior curvature when appropriate. The mass $M$ is
their arithmetic mean with nonnegative weights normalized to one. For
kinetic energy $p^\top M^{-1}p/2$, the function returns the dense
inverse mass and the ordered eigenvalues of each pair $(F_i,M)$.

```python
import numpy as np
from pilot_metric import pilot_metric

f = [np.eye(2), np.diag([1., 10000.])]
inverse, values = pilot_metric(f, weights=[1, 0])
print(values[:, -1])  # 1 and 10000
inverse, values = pilot_metric(f)
print(values[:, -1])  # 1 and just under 2
```

In a quadratic potential these are squared frequencies. An included
point satisfies $w_iF_i\preceq M$, so its largest eigenvalue is at
most $1/w_i$ for normalized positive $w_i$. A zero-weight point has no
such bound. In this example including the second point also makes one
squared frequency in the first region as small as $2/10001$. Moving
through the interior can become slow.

Use the result as a pilot diagnostic. Local Fisher matrices may miss
nonlinear or negative curvature. The bound says nothing about other
points. Check step sizes, divergences, trajectory lengths, mixing and
effective draws on fresh paths. Do not change the posterior density.
Use consistent parameter scaling and inspect ill-conditioned inputs
before adding a regularizer. The routine expects resolved real
positive definite matrices, including at points given zero weight.

Run `python -m pytest -q methods/pilot_metric` from the repository root
with NumPy, SciPy and pytest. The implementation uses NumPy. Tests
compare with a direct generalized eigensolver after a change of
coordinates and check the two analytic spectra. The method arose
from evaluating fixed NUTS metrics for nonlinear radiative transfer.
Only synthetic examples are included. The repository MIT license
applies.
