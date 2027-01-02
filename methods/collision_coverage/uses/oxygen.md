# Which O I electron collisions can an LS table supply?

Tested [exodepot 33da084](https://github.com/HajimeKawahara/exodepot/tree/33da0849f0e4f0a77380b8313ab141940cb61341)
with [ExoGibbs level potentials](https://github.com/HajimeKawahara/exogibbs/blob/f839b668bf4bc00614a13ed17f2c871f98b47e51/src/exogibbs/thermo/levels.py),
JAX 0.10.0 in float64 on CPU and NumPy 2.1.0. Keep the atom external.

## Before filling missing rates

For the 29-level [exojax-escape table](https://github.com/HajimeKawahara/exojax-escape/blob/d9cbb014d6724d45e74252bf6848c0e0ac586fc8/src/escape/data/metal_atoms.npz)
use the `O_I__` arrays. All 43 electron rows contain effective collision
strengths Υ. Pair `lower` with `upper` and use the first and last valid
`collision_x` samples per row (last index `collision_count - 1`).
Run [coverage](../) on all unordered pairs. Direct row lookup agreed.
The [reader](https://github.com/HajimeKawahara/exojax-escape/blob/d9cbb014d6724d45e74252bf6848c0e0ac586fc8/src/escape/metal_atom.py#L122-L219)
clamps endpoints and estimates missing rates, hiding both distinctions.

| T (K) | In table range | Outside range | No row |
| ---: | ---: | ---: | ---: |
| 5,000 | 43 | 0 | 363 |
| 20,000 | 40 | 3 | 363 |
| 100,000 | 9 | 34 | 363 |

At 5,000 K only 20 of the 90 pairs with spontaneous decay have rows.
All three [777 nm](https://arxiv.org/abs/1803.10531) pairs
(one-based levels 6 → 8, 9, 10) lack rows.
Some source rows already include extrapolation. These counts do not
measure the effect on a spectrum.

## Trial on the lowest seven terms

[Barklem (2007)](https://arxiv.org/abs/astro-ph/0609684) tabulates seven
terms. The [author's release](https://github.com/barklem/public-data/tree/cd2f54ed46687659017b343763e95478ed93653e/inelastic-O+e)
has 19. At each of eight temperatures from 1,000 to 100,000 K,
`OI+e_rates` lists 148 positive excitation coefficients in cm³/s and
23 explicit zeros. Treat zeros as model results. See the separate
[cross section check](../../maxwellian_collision_rates/uses/oxygen.md).

Map `OI_target` rows 1–7 to the first 13 levels in consecutive groups
of 3, 1, 1, 1, 1, 3, 3. The weight sums are 9, 5, 1, 5, 3, 15, 9.
Energies agree within 0.03 eV. Term labels alone can repeat.

Of 69 inter-term pairs at 5,000 K, 31 already have electron rows.
For the other 38, [statistical splitting](../../term_collision_rates/)
gives 29 positive estimates including the triplet (terms 4 → 6) and
nine zeros from five zero term coefficients. Of nine within-term pairs,
three have rows and six remain missing. No rates were overwritten.

Compare the 31 overlaps at common knots using the reader's
$q_{ij}=C\Upsilon_{ij}\exp[(\theta_i-\theta_j)/T]/(g_i\sqrt T)$
with $\theta=E/k_B$ in K and $C$ given by `COLLISION_CONSTANT`.
The largest $|q_{\rm split}/q_{\rm table}-1|$ was 6.54% at 5,000 K and 28.14%
at 1,000 K. STOUT partitions Υ by weight for the ground term.
The split here assigns equal excitation totals to its three sublevels.
The Boltzmann factor depends on the sublevel. Preserve existing rows.

Using only the split table at all eight temperatures, each source
sublevel recovered its term excitation totals within 1e−13 relative.
With unit total population and no driving, [GTH](../../differentiable_gth/)
matched normalized g exp(−θ/T) within 1.6e−14 relative.
At 5,000 K we fixed the upward rates and differentiated through
the reverse rates and GTH. Both JAX modes matched p(θ − ⟨θ⟩)/T² within 5.3e−13
relative. This tests thermal consistency. J-resolved branching,
other colliders and the higher levels remain open.

## Distribution decision

Use the Barklem release as an external reference and cite the paper.
For redistribution follow its [BSD 3-Clause license](https://github.com/barklem/public-data/blob/cd2f54ed46687659017b343763e95478ed93653e/LICENSE),
including the copyright, conditions, disclaimer and endorsement restriction.

Hold the combined atom. [Cloudy C23.01 STOUT provenance](https://github.com/HajimeKawahara/exojax-escape/blob/d9cbb014d6724d45e74252bf6848c0e0ac586fc8/src/escape/data/metal_provenance.json)
credits NIST (2014-01-09) for energies and transition probabilities.
The collision file combines Bell et al., Barklem via García Muñoz,
Wang & McConkey and other inputs. Retain the [Cloudy notice](https://github.com/HajimeKawahara/exojax-escape/blob/d9cbb014d6724d45e74252bf6848c0e0ac586fc8/src/escape/_licenses/Cloudy.txt)
and mark changes if adapting that software. Verify the separate data
rights before bundling. [NIST ASD](https://www.nist.gov/pml/atomic-spectra-database)
is SRD 78 and [NIST's terms](https://www.nist.gov/srd/public-law)
require prior permission for reproduction. No such permission was verified.
