# Profile a linear model with bounded group amplitudes

Fit sine and cosine coefficients subject to one amplitude limit per frequency,
or solve a least squares problem with other independent Euclidean balls.
For a whitened design X and residual y, supply K = XᵀX and the scores Xᵀy
in group-major order. Each group has the same width. Additional leading
axes enumerate independent residuals with a common design and limits.

```python
import numpy as np
from group_profile import profile

p = profile(np.eye(2), [[3., 4.]], [2.])
np.testing.assert_allclose(p["weights"], [[1.2, 1.6]])
assert abs(p["lower"] - 16.) < 1e-7
```

The gain is 2gᵀx − xᵀKx. At a feasible iterate x the tangent bounds the
maximum from above. Sum the products of each radius with the corresponding
norm of g − Kx and subtract xᵀ(g − Kx). Twice this difference bounds the
remaining gain. A curvature term covers small negative eigenvalues up to
eigensolver accuracy. Larger violations of positive semidefiniteness fail.
The original NumPy implementation uses accelerated projection with restarts.
It stores dense matrices. Use comparable scales and inspect the absolute gap
between upper and lower on each problem, including on early exit. The bounds
are numerical. Singular systems can have multiple optimal weights.

When comparing fixed signals, profile each residual separately, including
the reference model. Gain differences alone do not provide a significance
calibration. For worst-case bias of a linear contrast see
[group_bias_cone](../group_bias_cone/README.md).

Run `python -m pytest -q test_group_profile.py` here. See the
[numerical record](../../mceg/contracts/group_profile.yaml).
