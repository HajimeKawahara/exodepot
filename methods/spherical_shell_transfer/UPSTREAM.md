# Possible ExoJAX contribution

**Keep this method in exodepot for now.** If independent users need the
same geometry, the smallest useful contribution to `exojax.rt` may be
an ordered shell path function that handles an opaque core. It could serve
both transmission and internal radiation calculations. An ordinary transit
only needs summed distances, so the current chord matrices remain useful.

[The original proposal](https://github.com/HajimeKawahara/exojax/pull/861)
was closed without merging. The [comparisons](test_spherical.py) reproduce
both ExoJAX chord grids. The [sphere reuse](uses/uniform_sphere.yaml)
exercises a different observable. Its coarse quadrature conserved energy
while missing the analytic value. An angular grid suitable for one problem
could be a poor default for another.

Before proposing a transfer, test thin and highly nonuniform shells against
independent distances in a second project. Compare memory use and derivative
errors away from tangencies. Keep ray weights and physical closures with the
caller. Any adoption would carry its own code and tests into ExoJAX without a
runtime dependency on exodepot.
