# Upper bounds from a pair of absorption lines

Can any optical depth distribution with a given ceiling produce a measured
contrast? In each cell the stronger line loses a fraction $1-e^{-t}$ of its
incident light. The weaker line loses $1-e^{-qt}$ at the same velocity,
with an optical depth ratio in a specified interval inside $[0,1]$.
Examples include doublets with a common lower state and pairs of lines
with uncertain sublevel populations. The user supplies the ratio bounds.

`paired_support(a, b, tau_max, q_min, q_max)` returns the largest linear
combination of the two losses, cell by cell. Weights can have either sign.
They can include a stellar intensity, quadrature and the transpose of an
instrument response. Sum the result over the cells. The sum is sharp when
depth and ratio can vary independently from cell to cell. With shared
parameters or a common partial covering fraction it remains an upper bound.
Zero depth includes zero covering.

For nonnegative `b` choose the largest ratio. For negative `b` choose the
smallest. Test zero and the cap. An interior maximum is possible only for
$a>0$, $b<0$ and $0<q<1$, at $t=\log(a/(-bq))/(1-q)$.

For log spectra, pass the signed pixel weights and a valid cap on each
fractional pixel loss to `log_loss_weights` **before** applying the
transpose. The secant bounds $-\log(1-D)$ from above and the tangent at
zero bounds it from below. This step can loosen the bound.

```python
import numpy as np
from paired import log_loss_weights, paired_support

# A single detector pixel per line seeing two surface elements.
K = np.array([[0.1, 0.2], [0.1, 0.15]])
v = log_loss_weights([-0.4, 1.0], K.sum(axis=1))
a, b = v[:, None] * K
print(paired_support(a, b, 4.0, 0.1, 0.2).sum())
```

The model assumes pure extinction, dimensionless optical depths, a shared
velocity grid and known linear mixing of fractional losses. Emission,
uncertain backgrounds, different line profiles and stimulated terms can
invalidate an adopted ratio or detector model. This is a deterministic
bound. Noise and selection of the contrast need separate treatment.

Derived from a two-line detector calculation in the exojax-escape
experiments. The continuous maximization tightens a linear envelope used
there. MIT license. Requires NumPy. Run the synthetic checks with pytest
from the repository root.

```sh
python -m pytest -q methods/paired_line_bounds/test_paired.py
```

[Scoped MCEG record](../../mceg/contracts/paired_line_bounds.yaml)
