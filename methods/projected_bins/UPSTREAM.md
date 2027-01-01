# Propagate fitted noise into spectral bins with OrthRAMP

Use [factorize](https://github.com/HajimeKawahara/orthramp/blob/881c0fdad280c11c84b3cd3930c51e991e7eb3e7/src/orthramp/projection.py)
in a small example. For unit white noise and a matrix W of bin weights
on fitted residuals, set `H = op.apply(W.T)`. Then `H.T @ H` gives the
covariance of the sums. Singleton bins connect this calculation to
[held-out pixels](../deleted_blocks/uses/distillation.md).

In the [diagonal trail check](uses/trail.md), this Gram matrix agreed
with the sparse calculation within 3e−15 absolute for square grids of
side 2, 3, 4, 6 and 9. The smallest grid exposes loss of rank.
Keep the sparse two-sided implementation here. Next compare weighted
multi-pixel bins with direct refits of simulated noise and show why
inverting a binned covariance cannot recover individual predictions.
