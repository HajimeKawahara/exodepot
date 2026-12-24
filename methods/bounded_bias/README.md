# A contrast robust to groups of bounded nuisance amplitudes

Let y = A θ + B γ + ε with whitened noise of unit covariance. Each
group of γ has Euclidean norm at most ρ. Estimate fᵀθ. With full column
rank A, start with w = A (AᵀA)⁻¹ f and residualize B against A to give Z.
For any correction u the weight w − Z u still reproduces f. The method
minimizes z times its standard error plus the largest possible bias.
Any further component orthogonal to both A and B only increases noise.

```python
import numpy as np
from bias import adjust

A = np.array([[1.], [1.], [1.]])
B = np.eye(3)[:, :2]
w = np.ones(3)/3
Z = B - B.mean(0)
result = adjust((w@B).reshape(1, 2), Z.T@Z, w@w, .5, 1.645)
weight = w - Z@result['correction']
assert abs(weight.sum()-1) < 1e-10
```

Pass d = Bᵀw reshaped to one row per group in the column order of B,
K = ZᵀZ, v = wᵀw, ρ and z. For fixed Gaussian noise, fixed designs and
a prespecified bound, use the estimate minus `upper` as a one-sided
lower limit with coverage at least Φ(z). Data-dependent choice of the
contrast, bound or design needs separate calibration.

The objective is z √(v + uᵀKu) + ρ Σⱼ ‖(d − Ku)ⱼ‖. Replacing the second
term by pᵀ(d − Ku) with block norms of p at most ρ and minimizing over
u gives the dual lower bound dᵀp + √(v (z² − pᵀKp)). The code uses
accelerated projected gradient steps with backtracking inside the
ellipsoid. Inspect `upper - lower`. A finite iteration limit, a poorly
conditioned design or roundoff can leave a gap. Use a positive
semidefinite Gram matrix. The numerical check tolerates tiny errors.

See [Armstrong and Kolesár](https://swh.princeton.edu/~mkolesar/papers/optimal.pdf)
for background on Gaussian inference with bounded bias. Original NumPy
implementation under the repository license. Run
`python -m pytest -q test_bias.py` for the synthetic checks.
