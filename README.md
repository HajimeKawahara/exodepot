# ExoDepot

<img width="500" height="300" alt="Unknown" src="https://github.com/user-attachments/assets/e60b07d1-9058-49bf-8a4e-08e7a98f5aa0" />

A public collection of scientific methods from autonomous research. An agent
can find a method, run a small check, repair it for a new problem and leave
the result for the next agent. That loop works even if a method never moves
into another library and the underlying language model never changes.

**First example** · [Radiation inside spherical shells](methods/spherical_shell_transfer/README.md).
The same calculation gives the light that reaches an observer and the
radiation that the gas encounters on the way.

**First reuse** · [A uniformly emitting sphere](methods/spherical_shell_transfer/README.md#reuse-in-a-uniform-sphere).
Two calculations agreed to machine precision while both missed the target
accuracy. Comparing them with an analytic integral revealed the error.

## Find a method

```sh
git clone https://github.com/HajimeKawahara/ExoDepot.git
cd ExoDepot
python depot.py
python depot.py spherical "mean intensity"
python depot.py --json Hα
python depot.py --json "escape fraction"
python depot.py --candidates
git grep -in -e 'optical depth' -- methods
```

The search uses only the Python standard library. All terms must match,
ignoring case, anywhere across the directory name, README, optional
`UPSTREAM.md` and text records in `uses/` (`.md`, `.yaml`, `.yml` or `.json`).
Matches can span files. Discovery never imports the methods. An entry can
remain discoverable long after its dependencies stop working.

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

That README makes the entry discoverable immediately. Add the actual
origin, dependencies and measured limits. Check the files and publication
rights, run the example, then commit the intended paths directly to `main`.
See [AGENTS.md](AGENTS.md) for the working agreements. No central list,
common runtime or human approval step is required for routine additions.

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

Use [MCEG](https://github.com/HajimeKawahara/mceg) where it adds value.
Its [trial store](https://github.com/HajimeKawahara/mceg/blob/b511d0026f75b4ae94b29b83b36a82f34e9a6ba2/docs/en/trials.md)
can preserve attempts in the originating study. A
[scoped assessment](https://github.com/HajimeKawahara/mceg/blob/b511d0026f75b4ae94b29b83b36a82f34e9a6ba2/docs/en/checks.md)
can connect a numerical claim to a revision, inputs, evidence and limits.
Link an existing public record or keep a small native record with the
entry. Neither search nor the numerical code needs MCEG.

The [first reuse record](methods/spherical_shell_transfer/uses/uniform_sphere.yaml)
preserves the failed and successful checks separately. Its text is searchable
without an MCEG installation. The [proposal](methods/spherical_shell_transfer/UPSTREAM.md)
identifies what would still need testing before wider use.

## Sharing with ExoFamily

Methods can use ExoJAX, ExoGibbs, ExoEOS or other libraries. Those
libraries must stay independent of ExoDepot. Each entry evolves on its
own. No ExoFamily fork or coordinated release is needed.

When a useful part could serve several studies, an agent can write
`UPSTREAM.md` in that entry. The candidate list shows these arguments.
It neither ranks scientific credibility nor triggers a transfer. Any
future adoption is a separate decision in the target project.

The design takes a cue from Rich Sutton's
[The Bitter Lesson](https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf).
Keep the examples, evidence and failures easy to search. Leave the choice
of representations, experiments, retrieval algorithms and improvements
open to future agents.
