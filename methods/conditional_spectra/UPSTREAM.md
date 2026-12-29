# Conditional spectral likelihoods with OrthRAMP

[OrthRAMP PR #8](https://github.com/HajimeKawahara/orthramp/pull/8) proposes a
[four-pixel example](https://github.com/HajimeKawahara/orthramp/blob/ca647f167976ca9210b9d4345e2a1bb0ce256a56/examples/conditional_spectra.py)
using `factorize` and `op.apply`. For exact means
`B @ y` of the same spectrum with fixed Gaussian covariance `C`, use
design `C @ B.T` and the Cholesky root of `C`. With all pixels retained,
the squared norm of `op.apply(r)` equals `rᵀ Tᵀ T r` for each residual.

The bin means favor a flat spectrum over a fixed line. The log likelihood
ratio for the line is −16/15 from the means and +56/15 from the remaining
information, giving +8/3 in total. Both terms agreed with `Conditional.log_ratio`
at [7735bdf](https://github.com/HajimeKawahara/exodepot/tree/7735bdf87a6ff2d074e852db8ea106d1ba49a814)
within 2e−15 on CPU with JAX 0.10.0 in float64. Using `B.T` alone missed
the total by 8/15 with correlated noise across the bin boundary.

The [local check](test_conditional.py) verifies the likelihood partition
independently using covariance solves.
The [spectral separation example](uses/separation.md) tests the same
design within exodepot and shows the effect of a missing pixel.

The [direct OrthRAMP comparison](uses/orthramp.md) confirms the full
identity on two binnings with gaps and redundant rows. The masked example
matches an explicit conditional covariance. A discarded pixel can still
contribute to a measured bin. Conditioning after such a mask stays here.
