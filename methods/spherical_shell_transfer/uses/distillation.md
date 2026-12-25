# Distillation of spherical shell paths

[ExoJAX PR #862](https://github.com/HajimeKawahara/exojax/pull/862) merged
`exojax.rt.spherical_shell_paths` into [develop](https://github.com/HajimeKawahara/exojax/commit/f034fc9024267261d75c6d11c503eafc3c9f0280).
The [earlier proposal](https://github.com/HajimeKawahara/exojax/pull/861)
also included transfer and was closed without merging. Emission needs
the order of the visits. For transit absorption the existing chord matrices
give the total distance per layer after scaling by layer thickness.
Ray weights, transfer and physical closures remain with the caller.

## Merge check

With [exodepot at 40e78c2](https://github.com/HajimeKawahara/exodepot/tree/40e78c2e03f1d87c594e59a91755c83dff0cfdae)
and the merge above, all seven ExoJAX chord and path tests passed on CPU
with JAX 0.10.0. Repeating the comparison below gave the same error bounds
and all 17 tests passed with the merged function. In the uniform sphere,
four nodes still missed by 9.88e−5 at depth 10. Both 64-node errors were
below 4.4e−14. Energy conservation alone cannot select an angular grid.

The [zoned solver](../../zoned_shells/) gave the same ordered lengths
(float64, relative tolerance 1e−14) and core hits with one zone, radii
`[2, 4, 5]` and impacts `[0, 2, 3, 4, 5, 6]`. Reverse the edge order and
layer numbering for ExoJAX, drop zero lengths and combine consecutive
visits to the same layer. Conical boundaries remain specific to the zoned solver.

## Import switch

The [solver](https://github.com/HajimeKawahara/exodepot/blob/217fb05ff9e069fd735b67586c367ec81f89f221/methods/spherical_shell_transfer/spherical.py)
now imports the function and `ShellPaths` from ExoJAX. Existing imports
from `spherical` still work. Use the [tested revision](../README.md#reproduce-the-blue-ray)
or a later version that includes the function. ExoJAX v2.6.1 lacks it.

All 22 CPU tests passed with the merged ExoJAX revision and JAX 0.10.0.
These include the four methods below, a check that both imports return
the same function and four line exchange tests that use the shared
averages. The [uniform sphere](uniform_sphere.yaml) still fails the
four-node accuracy target and passes at 64 nodes. The earlier
[method records](https://github.com/HajimeKawahara/exodepot/tree/ca604b217371a7822699331594ef6c357ea68e8e/mceg/contracts)
and [sphere results](https://github.com/HajimeKawahara/exodepot/blob/ca604b217371a7822699331594ef6c357ea68e8e/methods/spherical_shell_transfer/uses/uniform_sphere.yaml)
retain the original local geometry and test revisions.

## Pre-merge comparison

Compared the [exodepot geometry](https://github.com/HajimeKawahara/exodepot/blob/2cf8b4ae04172d2e7955c807686a2689479a13d1/methods/spherical_shell_transfer/spherical.py)
with the [proposed ExoJAX geometry](https://github.com/HajimeKawahara/exojax/blob/d43ee0d1f66c9bb77fddb84f9cc98823e7a41dc9/src/exojax/rt/chord.py)
on CPU with JAX 0.10.0. A thin shell exposed cancellation in the difference
of two nearly equal half chords. When the ray crosses both edges, their
half chords are $z_i=\sqrt{R_i^2-b^2}$. The proposal evaluates
$z_1-z_2=(R_1-R_2)(R_1+R_2)/(z_1+z_2)$ with the outer edge first.

For radii `[1 + 2**-20, 1, 0]` and impact 0.5, the outer segment has
length 1.10120807156e−6. Its float32 relative error fell from 2.84e−2 to
3.78e−8. The [regression test](https://github.com/HajimeKawahara/exojax/blob/d43ee0d1f66c9bb77fddb84f9cc98823e7a41dc9/tests/unittests/rt/test_spherical_shell_paths.py)
also checks the derivative with respect to impact.

On a nonuniform grid, compare each near-side length with the difference
of square roots evaluated at 70-digit precision on the float32 inputs.
Use the same precision for the analytic derivative away from tangencies.

```python
radius = [1.7, 1.6, 1.5, 1 + 2**-16, 1 + 2**-20, 1., .9]
impact = [0., .5, .89, .9, .95, 1., 1 + 2**-21, 1.5, 1.6, 1.7, 1.8]
```

The proposed function gave relative errors below 1.10e−7 for all 43
nonzero lengths and 1.43e−7 for 23 nonzero derivatives. For 2048 rays
and 256 shells, JAX estimated 4 MiB of temporary memory for either
float32 implementation.

In a temporary copy, replacing only the path function with
`from exojax.rt import spherical_shell_paths` passed all 17 tests in
`spherical_shell_transfer`, `moving_line_overlap`, `spherical_scattering`
and `nlte_shells`. The [uniform sphere](uniform_sphere.yaml) retained
its four-node quadrature error of 9.88e−5 and passed at 64 nodes.
These synthetic checks cover straight rays through complete shells.
Sector cuts and the choice of angular weights remain with the caller.
