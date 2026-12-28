# Predict held-out pixels with OrthRAMP

Start with a worked example using [OrthRAMP](https://github.com/HajimeKawahara/orthramp/blob/06f7e35a13b3f20ff9e7bfb72bbff5462ccb55d1/src/orthramp/core.py).
For a fixed linear Gaussian fit, whiten the residual, design and a unit
vector at pixel i with the same Cholesky factor. Score the vector as a
signed proposal. For an identifiable deletion, `amplitude` is the observed
minus predicted value at i, `1/q` is its predictive variance and
`delta_chi2` is its squared standardized error.

For a block, use [factorize](https://github.com/HajimeKawahara/orthramp/blob/06f7e35a13b3f20ff9e7bfb72bbff5462ccb55d1/src/orthramp/projection.py) once.
Apply the operator to the original residual and the selected identity
columns to obtain r and H. Solve (HᵀH)e = Hᵀr. The covariance is (HᵀH)⁻¹.
In the [correlated fixture](test_deletion.py) at ρ = 0.8, deleting rows
[9, 2, 4] together gave χ² = 2.93321. Adding their separate scores gave
2.70976.

At [9c68896](https://github.com/HajimeKawahara/exodepot/tree/9c688960f6b3c6147cecdfca2aa171ff7eec0321) with JAX 0.10.0 on CPU in float64, 24 singleton
and six block comparisons matched direct refits within 7e−15 in error,
covariance and χ². The same tolerance held for the block above after
masking rows [0, 5, 7] and factoring the retained covariance.

Keep a separate conditioning check. With unit noise, residual [0, 1, 0]
and one design column [1, 1e−6, 0], pixel 0 is resolved for scoring but
has predictive variance near 1e12. The local deletion guard rejects it.
Test sensitivity to this threshold before exposing an API. Keep
[grid averaging](../predictive_grid/) separate.
