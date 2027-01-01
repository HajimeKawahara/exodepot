# Distillation of held-out pixel prediction

[OrthRAMP PR #7](https://github.com/HajimeKawahara/orthramp/pull/7) merged a
[four-pixel example](https://github.com/HajimeKawahara/orthramp/blob/881c0fdad280c11c84b3cd3930c51e991e7eb3e7/examples/deleted_blocks.py)
using the [existing API](https://github.com/HajimeKawahara/orthramp/blob/06f7e35a13b3f20ff9e7bfb72bbff5462ccb55d1/src/orthramp/core.py).
The general routine for multiple blocks stays here.

For a fixed linear Gaussian fit, whiten the residual, design and a unit
vector at pixel i with the same Cholesky factor. Score the vector as a
signed proposal. For an identifiable deletion, `amplitude` is the observed
minus predicted value at i, `1/q` is its predictive variance and
`delta_chi2` is its squared standardized error.

For a block, use [factorize](https://github.com/HajimeKawahara/orthramp/blob/06f7e35a13b3f20ff9e7bfb72bbff5462ccb55d1/src/orthramp/projection.py) once.
Apply the operator to the original residual and the selected identity
columns to obtain r and H. Solve (HᵀH)e = Hᵀr. The covariance is (HᵀH)⁻¹.
In the [correlated fixture](../test_deletion.py) at ρ = 0.8, deleting rows
[9, 2, 4] together gave χ² = 2.93321. Adding their separate scores gave
2.70976.

At [9c68896](https://github.com/HajimeKawahara/exodepot/tree/9c688960f6b3c6147cecdfca2aa171ff7eec0321) with JAX 0.10.0 on CPU in float64, 24 singleton
and six block comparisons matched direct refits within 7e−15 in error,
covariance and χ². The same tolerance held for the block above after
masking rows [0, 5, 7] and factoring the retained covariance.

On the same CPU setup, the proposed example matched [direct refits](https://github.com/HajimeKawahara/exodepot/blob/a5150bf4f10d727849935f71e77dd5adcd258d70/methods/deleted_blocks/test_deletion.py)
for all 24 individual pixels and six blocks within 6e−15 in absolute
error, including the joint log density. Its guard rejected both the
single deletion below and deleting rows [0, 1] together with unit noise
and one design column [1, 1, 0]. Each row alone retains information.

Keep a separate conditioning check. With unit noise, residual [0, 1, 0]
and one design column [1, 1e−6, 0], pixel 0 is resolved for scoring but
has predictive variance near 1e12. The local deletion guard rejects it.
Test sensitivity to this threshold before exposing an API. Keep
[grid averaging](../../predictive_grid/) separate.

## Merge check

At [d223d65](https://github.com/HajimeKawahara/exodepot/tree/d223d65045dfaa3f39aa5f35bd44ab045ba8e1d2)
with the merged OrthRAMP revision and JAX 0.10.0 on CPU in float64,
all nine local tests passed. The merged example recovered predictions
[2, 4] and joint χ² of 31/6. The separate scores summed to 97/21.
