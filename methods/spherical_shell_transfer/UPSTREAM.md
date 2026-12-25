# Distillation into ExoJAX

[ExoJAX PR #862](https://github.com/HajimeKawahara/exojax/pull/862) proposes
`exojax.rt.spherical_shell_paths` for ordered shell visits with an opaque
core. The [comparison](uses/distillation.md) covers thin shells, derivatives
and use with four exodepot methods. The existing chord matrices serve
transits that only need total distance per layer.

[The original proposal](https://github.com/HajimeKawahara/exojax/pull/861)
was closed without merging. The [comparisons](test_spherical.py) reproduce
both ExoJAX chord grids. The [sphere reuse](uses/uniform_sphere.yaml)
exercises a different observable. Its coarse quadrature conserved energy
while missing the analytic value. An angular grid suitable for one problem
could be a poor default for another.

Keep the local implementation until a released ExoJAX provides the function.
Then repeat the comparison against that release before switching imports.
Record the new revision and retain earlier checks at their original pins.
The transfer solver, weights and physical closures stay outside this proposal.
