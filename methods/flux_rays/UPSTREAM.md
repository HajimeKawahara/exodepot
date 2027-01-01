# A limit of quadratic limb darkening in ExoJAX

Add a worked check to [the quadratic fit](https://github.com/HajimeKawahara/exojax/blob/f034fc9024267261d75c6d11c503eafc3c9f0280/src/exojax/postproc/limb_darkening.py).
Use [direct ray intensities](https://github.com/HajimeKawahara/exojax/blob/f034fc9024267261d75c6d11c503eafc3c9f0280/src/exojax/rt/rtransfer.py) at the target
angle as a reference. The [two-layer example](uses/gray_emission.md)
has vertical depths [4, 1] and sources [1e−4, 1] from top to bottom.

With ExoJAX at the linked revision, [9c68896](https://github.com/HajimeKawahara/exodepot/tree/9c688960f6b3c6147cecdfca2aa171ff7eec0321) and JAX 0.10.0
on CPU in float64, fit the outgoing rays with their Gauss–Legendre
weights. At μ = 0.4, the normalized law 1 − 0.6 u₁ − 0.36 u₂ gave
−0.03439 for four rays and −0.03391 for 64. The direct intensity
was positive at 0.00014167 in source units. Check the angular law even
after the flux converges.

Show how to check the minimum over [0, 1] at both endpoints and any
interior stationary point. Compare with direct rays before applying
rotation. Test realistic source gradients before proposing a different
interpolator. Clipping would change the integrated flux.

## Can rotation average away the error?

At [d223d65](https://github.com/HajimeKawahara/exodepot/tree/d223d65045dfaa3f39aa5f35bd44ab045ba8e1d2),
use the same two layers and a surface point with μ = 0.4 + 0.05 cos α.
For each law divide the intensity by its own value at μ = 1. The mean
of μ times the normalized two-layer intensity was +0.005397 over 4096
uniform phases. With [ExoJAX](https://github.com/HajimeKawahara/exojax/blob/a285542ec89aeccf37e393c2f62b35262500869c/src/exojax/postproc/limb_darkening.py)
on the same CPU setup, the 64-ray quadratic law gave −0.012025.
Its phase sum agreed with the [visibility moment](../visible_modes/)
within 1e−13 relative. A full rotation can preserve the wrong sign.
