# How much should residual scores vary across blocks?

Use `block_moments` to check time correlation after a linear fit. Supply
one scalar score per exposure, such as a residual projected on a fixed
line contrast. Concatenate the visits in time order within each visit.
The covariance must describe the scores under a zero-mean Gaussian
model, including the effect of fitting the data. It can be singular.

```python
import numpy as np
from blocks import block_moments

x = [1., -1., 2., -2.]
c = np.eye(4) - np.ones((4, 4)) / 4
observed, expected, cov = block_moments(x, c, [2, 2], [1, 2, 3])
```

At each width L, split each visit into consecutive blocks and add their
squared sums. Average over L offsets of the block boundaries, retaining
the shorter end blocks. For a pair of samples i and j in the same
visit the fraction sharing a block is Kᵢⱼ = max(1 − |i − j| / L, 0).
Other pairs have weight zero. The observed energy is xᵀKx. Expanding
Gaussian fourth moments gives expectation tr(KC) and cross-covariance
2 tr(KCJC) for two widths with matrices K and J. Cross-visit noise
covariance enters this last expression. All outputs retain input order.

Widths count samples. Split visits at gaps as appropriate. The method
needs dense matrices and works best for modest series. Fitted or selected
covariances, non-Gaussian tails and time-dependent signal errors can
change the distribution. A large residual energy can have several causes.
The moments alone do not give a confidence level or an effective number
of independent measurements.

Run `python -m pytest -q test_blocks.py` with NumPy and pytest. The tests
enumerate all offsets and integrate a singular Gaussian example using
a product quadrature exact through fourth order.
