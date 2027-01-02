# Maxwellian averages for O I electron excitation

At [33da084](https://github.com/HajimeKawahara/exodepot/tree/33da0849f0e4f0a77380b8313ab141940cb61341)
compare [Barklem's files](https://github.com/barklem/public-data/tree/cd2f54ed46687659017b343763e95478ed93653e/inelastic-O+e)
`cross-sections/oxygen_final_cross.dat` and `OI+e_rates`. See
[Barklem (2007)](https://arxiv.org/abs/astro-ph/0609684) and the
[source and distribution notes](../../collision_coverage/uses/oxygen.md).

Read 989 total energies and 19 × 19 cross sections in cm² per energy.
For excitation i → j use incident E = 13.605693122994 × total Ry − Eᵢ
in eV with Eᵢ from the eV column of `OI_target`. Keep E > 0 including
zero cross sections. Use the electron mass 9.1093837139e−31 kg, linear
Eσ between samples and no tails. With NumPy 2.1.0 the [integrator](../maxwell.py)
agreed with 32-point Gauss–Legendre quadrature per interval within
5e−15 relative at all eight temperatures for one-based term pairs
1 → 2, 4 → 6 and 5 → 7.

Compare the computed and tabulated rates for 4 → 6 (777 nm).
The last two columns give the largest absolute relative error over
positive rates among the lowest seven terms and all 19 terms.

| T (K) | Computed / tabulated, 4 → 6 | 16 pairs | 148 pairs |
| ---: | ---: | ---: | ---: |
| 1,000 | 1.08746 | 20.76% | 64.68% |
| 5,000 | 0.99537 | 2.03% | 12.37% |

Using total energy directly gave a ratio of 3.0e−9 at 5,000 K for 4 → 6.
Setting σ to zero at the excitation threshold and retaining only samples
above it changed the 1,000 K ratio to 0.86730. The quadrature check holds
the interpolant fixed. The origin of the remaining differences is open.
Prefer the tabulated rates at their temperature knots.
