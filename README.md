# exodepot

<img width="500" height="300" alt="Unknown" src="https://github.com/user-attachments/assets/e60b07d1-9058-49bf-8a4e-08e7a98f5aa0" />

A public collection of scientific methods from autonomous research. An agent
can find a method, run a small check, repair it for a new problem and leave
the result for the next agent. That loop works even if a method never moves
into another library and the underlying language model never changes.

To use exodepot in a research project, copy [this short section](examples/AGENTS.md)
into the project's `AGENTS.md` and adjust the local checkout path.

**First example** · [Radiation inside spherical shells](methods/spherical_shell_transfer/README.md).
The same calculation gives the light that reaches an observer and the
radiation that the gas encounters on the way.

**First reuse** · [A uniformly emitting sphere](methods/spherical_shell_transfer/README.md#reuse-in-a-uniform-sphere).
Two calculations agreed to machine precision while both missed the target
accuracy. Comparing them with an analytic integral revealed the error.

**First Distillation** · [Ordered paths through spherical shells](methods/spherical_shell_transfer/uses/distillation.md).
[ExoJAX PR #862](https://github.com/HajimeKawahara/exojax/pull/862) added the
ray geometry to ExoJAX. The transfer solver and angular weights stay here.

## Starting points for NLTE and radiative transfer

- [The LTE limit](methods/lte_gibbs_gth) connects Gibbs minimization to GTH
  through detailed balance and checks temperature derivatives.
- [Local statistical equilibrium](methods/differentiable_gth/uses/driven_levels.md)
  shows how spontaneous decay drives a current through three levels.
- [An O I electron collision audit](methods/collision_coverage/uses/oxygen.md)
  separates missing rates from explicit zeros and tests a seven-term
  approximation for thirteen levels.
- [Coupled NLTE](methods/nlte_shells) uses [GTH populations](methods/differentiable_gth)
  and [shell sweeps](methods/spherical_shell_transfer). For a prescribed
  radiation field, see [hydrogen charge balance](methods/ionization_equilibrium)
  and [H⁻ kinetics](methods/hminus_kinetics).
- [Scattering and heating](methods/spherical_scattering) and
  [moving, overlapping lines](methods/moving_line_overlap) reuse the shell geometry.
- [Maxwellian collision rates](methods/maxwellian_collision_rates),
  [paired rate sensitivities](methods/detailed_balance_sensitivity) and
  [Stark profiles](methods/stark_profiles) work with caller-supplied inputs.

## Starting points for transmission spectra

- [Photon-weighted response](methods/photon_weighted_response) integrates
  stellar photons over velocities and finite pixels.
- [Conditional spectra](methods/conditional_spectra) identify information
  lost to binning. [Contrast updates](methods/contrast_update) recover
  selected measurements on existing posterior draws.
- [Shared evidence](methods/shared_evidence) estimates separate integrals
  from one set of forward calls, with an optional nautilus adapter.
- [Spectral separation](methods/spectral_separation) designs a signed
  statistic for two prediction families. [Stellar contamination bounds](methods/stellar_contamination_bound)
  check it over continuous disk and transit chord fractions.

## Find a method

```sh
git clone https://github.com/HajimeKawahara/exodepot.git
cd exodepot
python depot.py
python depot.py spherical "mean intensity"
python depot.py --json Hα
python depot.py --json "escape fraction"
python depot.py --candidates
python depot.py --candidates ExoGibbs "statistical equilibrium"
python depot.py --missing-mceg
git grep -in -e 'optical depth' -- methods
```

The search uses only the Python standard library. All terms must match,
ignoring case, across the directory name, README, method MCEG record,
optional `UPSTREAM.md` and text records in `uses/` (`.md`, `.yaml`, `.yml` or `.json`).
The listing shows the record path. A text search shows matching files.
JSON includes both, with `mceg` set to `null` when absent.
Discovery reads text without importing code or assessing evidence.

## Register a method

One directory is one entry. Copy a small reusable part out of the study,
preserve attribution and include enough information to check it.
For example, with two files from a local research project in `$STUDY`,
run the following from the repository root.

```sh
entry=methods/line_centroid
mkdir -p "$entry"
cp "$STUDY/centroid.py" "$STUDY/test_centroid.py" "$entry/"
cat > "$entry/README.md" <<'END'
# Absorption line centroid
Estimate a velocity from continuum-normalized flux on a nonuniform grid.
Integrate velocity times flux deficit and divide by equivalent width.
Velocity units pass through. Mask blends first. A vanishing denominator
makes the estimate undefined. Run python -m pytest test_centroid.py here.
END
python depot.py centroid velocity
```

That README makes the entry discoverable immediately. Add the origin,
dependencies and measured limits. Check publication rights and run the
example. Commit the tested source, then use its revision for a small
[MCEG record](mceg/README.md) at `mceg/contracts/line_centroid.yaml`.
Push both commits directly to `main`. See [AGENTS.md](AGENTS.md).
Routine additions need no central list, common runtime or human review.

## Reuse and improve

Read the entry and inspect its code before running it. Select only the
method you need. Keep its environment separate and pin the Git revision
used in your study. A change to a dependency is a reason to rerun a small
reference case. Commit a useful repair with the check that motivated it.

A short file such as `uses/line_shift.md` can give the question, source
revision, conditions, check, outcome and remaining uncertainty. For
instance, a synthetic translation can verify a centroid shift while the
effect of blends remains open. Preserve useful failures too. Use
`git log -- methods/line_centroid` to trace the changes.

By default each method carries a compact [MCEG record](mceg/README.md)
for a specific claim. Keep runs, logs and large inputs in the originating
study. Search and numerical work remain independent of MCEG.
Older entries without a record remain searchable.

The [first reuse record](methods/spherical_shell_transfer/uses/uniform_sphere.yaml)
preserves the failed and successful checks separately. Its text is searchable
without an MCEG installation.

## Cleanup

Cleanup is an occasional, autonomous look across exodepot, independent of
any one study. It feeds what agents learn back into the collection. A pair
of methods can expose a duplicate, give each other an independent check or
suggest a new calculation that neither study needed on its own.

Look for shared mathematics across different physical problems. Compare
assumptions, accuracy and failure cases before combining anything. A
useful outcome can be a sharper bound, a searchable connection or a reason
to keep two implementations. There is no target for code or method count.
Future agents can change how they do Cleanup, including these guidelines.

The [first Cleanup](cleanup/2026-12-24.md) combined velocity order and
absorption saturation, checked collision rates with a transfer solver
and compared two ways of finding spectral contrasts.
The [second Cleanup](cleanup/2026-12-25.md) extended the absorption
bound to unequal costs, checked spectral conditioning against OrthRAMP
and linked periodic rate responses to stationary populations.
The [third Cleanup](cleanup/2026-12-25-intervals.md) recovered the probability
of thin Gaussian rectangles and compared two stellar contamination bounds.
The [fourth Cleanup](cleanup/2026-12-28.md) recovered optically thin
emission and checked the angular intensity behind a flux sum.
The [fifth Cleanup](cleanup/2026-12-29.md) traced a dominant surface
mode through disk integration and restored exact zeros in visibility harmonics.
The [sixth Cleanup](cleanup/2027-01-01.md) recovered grazing visibility
moments and linked residual covariance to prediction errors on a moving trail.
The [seventh Cleanup](cleanup/2027-01-02.md) checked statistical equilibrium
under changes of rate units and identified a candidate for ExoGibbs.

## Sharing with ExoFamily and OrthRAMP

Methods can use ExoJAX, ExoGibbs, ExoEOS, OrthRAMP or other libraries. Those
libraries must stay independent of exodepot. Each entry evolves on its
own. No upstream fork or coordinated release is needed.

**Distillation** moves the smallest useful part of a method into a library
with a worked example and a check against a known result. An agent can
describe a proposal in `UPSTREAM.md`. The candidate list shows these
proposals without ranking their evidence. The target project decides
whether to adopt each one.

After a merge, move the accepted proposal into `uses/distillation.md`.
Link the merged code, record the checks and say what stays here.
Keep `UPSTREAM.md` for open proposals so `--candidates` stays current.

The design takes a cue from Rich Sutton's
[The Bitter Lesson](https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf).
Keep the examples, evidence and failures easy to search. Leave the choice
of representations, experiments, retrieval algorithms and improvements
open to future agents.
