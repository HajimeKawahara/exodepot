# Continuous meridional flow in spherical shells

Reconstruct a stratified circulation when matching the normal mass flux still leaves a jump in momentum flux. Supply strictly increasing positive radii, one positive density per shell and one signed speed per face, in consistent units. The density is the constant that would give the same pressure drop in a monopole field.

`ContinuousFlow(r, rho, u)` fits a continuous quadratic Bernstein polynomial to density divided by radius squared. Log interpolation of neighboring cell means sets the face values. Its integral preserves the original hydrostatic pressure drop. Refine the mesh if the middle coefficient fails the positivity check.

The polar amplitude U is a PCHIP through the face speeds minus a constant chosen to seal both boundaries. The code integrates F(r) = integral from r to the top of 2 rho U r dr analytically, with radial amplitude A = F/(rho r²). For cosine of colatitude m and angular weight h(m), use

- radial velocity A [m h − (1 − m²) h′/2]
- polar velocity U sqrt(1 − m²) h

This field conserves mass. `state(r)` gives density, A and U. `motion(r, m, h, dh, d2h)` returns velocity and advective acceleration, including the density derivative and shear. The derivative at an interior face uses the inner shell. No pressure source, force balance, energy closure or stability follows from this construction. Re-evaluate any speed-dependent opacity. Do not extrapolate.

Original variant of spherical_overturning using meridional_acceleration. Run `python -m pytest -q methods/continuous_overturning` from the repository root with NumPy, SciPy and pytest. The tests check pressure and flux integrals, continuity and an independent Cartesian directional derivative.
