# Third Cleanup · 2026-12-25

The search covered 91 entries at [84c06e4](https://github.com/HajimeKawahara/exodepot/tree/84c06e472aede5dc4ecddd285b4daa245f4e9f54).
The only identical multiline Python function bodies across entries were
JAX precision fixtures.

## Thin Gaussian rectangles

For independent standard normals, the probability of [−1, 1] × [−w/2, w/2]
is erf(1/√2) erf(w/√8). With the default axis, the
[earlier solver](https://github.com/HajimeKawahara/exodepot/blob/84c06e472aede5dc4ecddd285b4daa245f4e9f54/mceg/contracts/gaussian_rectangle.yaml)
underestimated the log probability by 9.81e−5 at w = 1e−12.
At 1e−18 the two conditional CDFs rounded to the same value and the solver
raised an error.

[Uniform amplitude integration](../methods/uniform_amplitude/) suggested
integrating the density directly when it varies little. The
[rectangle solver](../methods/gaussian_rectangle/) now uses its own
four-node rule there. Both axes agree with the product above within
2e−14 in log probability for the tested widths. [Scaled adaptive integration](../mceg/contracts/gaussian_rectangle.yaml)
also checked correlated tails out to 40 standard deviations. A fixed
outer rule can still miss a narrow peak.

## Stellar covering fractions

With one active component, [mixing the endpoint spectra](../methods/stellar_mixture/uses/fractions.md)
reproduced the interior maximum of a signed transit contrast.
With multiple alternatives, independent disk and chord mixtures can
admit different temperatures. The paired calculation remains useful
when the same component must appear in both regions.
