# Propagate fitted noise into spectral bins with OrthRAMP

[OrthRAMP PR #9](https://github.com/HajimeKawahara/orthramp/pull/9) merged a
[five-pixel example](https://github.com/HajimeKawahara/orthramp/blob/8431d3097989419865b33d629583a95aded96076/examples/projected_bins.py)
using [factorize](https://github.com/HajimeKawahara/orthramp/blob/881c0fdad280c11c84b3cd3930c51e991e7eb3e7/src/orthramp/projection.py).
For unit white noise and a matrix W of bin weights
on fitted residuals, set `H = op.apply(W.T)`. Then `H.T @ H` gives the
covariance of the sums. Singleton bins connect this calculation to
[held-out pixels](../../deleted_blocks/uses/distillation.md).

In the [diagonal trail check](trail.md), this Gram matrix agreed
with the sparse calculation within 3e−15 absolute for square grids of
side 2, 3, 4, 6 and 9. The smallest grid exposes loss of rank.
The sparse two-sided implementation stays here.

## Merge check

Fit one level to all five pixels and average the first and last pairs
separately. Each residual mean has variance 0.3 and their covariance
is −0.2. Their difference cancels the fitted level and has variance 1.
Keeping only the diagonal gives 0.6. These averages discard the
within-pair differences, so their covariance cannot recover predictions
for individual pixels.

With [exodepot at 6409040](https://github.com/HajimeKawahara/exodepot/tree/6409040b3a50c3e2363d4c92a4b259788877340f)
and the merged OrthRAMP revision, refit all 32 equally likely vectors of
five independent ±1 errors by least squares. Repeat with weights
(0.25, 0.75) and (0.6, 0.4) on the two pairs. Both population covariances
and the sparse results agreed with OrthRAMP within 2e−16 absolute
on CPU with JAX 0.10.0 and NumPy 2.1.0 in float64.
