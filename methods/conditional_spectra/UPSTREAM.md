# A possible OrthRAMP example

For a full native spectrum the precision `TᵀT` should equal the normal
projection from [OrthRAMP](https://github.com/HajimeKawahara/orthramp)
with design `C @ B.T` and Cholesky root of `C`. A short worked example
could connect its whitened projection to conditional likelihoods.
The [local check](test_conditional.py) verifies the likelihood partition
independently using covariance solves.
The [spectral separation example](uses/separation.md) tests the same
design within exodepot and shows the effect of a missing pixel.

A mask applied before whitening can remove rows that contributed to the
observed means. The partial conditional operator must retain that
information. Before proposing a library example, compare the two full
operators on a second binning with gaps and redundant rows, then compare
the partial result to an explicit conditional covariance. Keep the dense
reference and the exploratory interface here pending that check.
