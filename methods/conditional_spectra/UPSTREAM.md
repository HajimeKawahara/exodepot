# A possible OrthRAMP example

For a full native spectrum the precision `TᵀT` should equal the normal
projection from [OrthRAMP](https://github.com/HajimeKawahara/orthramp)
with design `C @ B.T` and Cholesky root of `C`. A short worked example
could connect its whitened projection to conditional likelihoods.
The [local check](test_conditional.py) verifies the likelihood partition
independently using covariance solves.
The [spectral separation example](uses/separation.md) tests the same
design within exodepot and shows the effect of a missing pixel.

The [direct OrthRAMP comparison](uses/orthramp.md) confirms the full
identity on two binnings with gaps and redundant rows. The masked example
matches an explicit conditional covariance. A discarded pixel can still
contribute to a measured bin. An upstream example would need to state
which observation supplied each mean and when the mask was applied.
