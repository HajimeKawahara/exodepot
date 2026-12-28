# Method evidence

Default to one short native [MCEG](https://github.com/HajimeKawahara/mceg)
contract in `mceg/contracts/NAME.yaml` per `methods/NAME`. Its purpose is
to answer a question a later researcher can check. For example, does the
[NLTE derivative](contracts/nlte_shells.yaml) include radiation feedback?

## Inspect and rerun

Use [MCEG 0.3.2](https://github.com/HajimeKawahara/mceg/tree/129c90b755aa9edf17101e570ebe6e099627dfe2)
in a separate environment. The method contracts use schema 0.6.
From the exodepot root run

```sh
python -m pip install 'mceg==0.3.2'
python depot.py --json NLTE
python depot.py --missing-mceg
mceg check .
record=mceg/contracts/nlte_shells.yaml
mceg explain "$record" --assessment checked --root .
mceg check "$record" --assessment checked --root .
```

Discovery checks presence. The unscoped MCEG report can show
`UNKNOWN` for reuse. Select an assessment to inspect its stored judgment
and compare file hashes. The initial contracts share the assessment ID
`checked`, so `mceg check . --assessment checked --root .` checks them
together. A hash mismatch signals changed inputs to the assessment.
Scientific applicability remains open even when a numerical check passes.

To verify behavior, inspect the test and run `contexts[].settings.rerun`
in the method environment. For the small two-shell problem that is

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/nlte_shells/test_nlte.py
```

## Add or update a record

1. Commit the implementation and a small runnable check. Get the tested
   revision with `git rev-parse HEAD` and the file digests with `sha256sum`.
2. Follow [a small example](contracts/maxwellian_collision_rates.yaml).
   Record assumptions, limits, the precise claim, conditions, measured
   outcome and who checked it. Pin imported local code in `selected_files`
   and the test driver in `artifacts`. For an untested draft, leave
   `assessments` empty. A failed comparison can support a useful limit.
3. Check that record against the tested files and commit the YAML.
   Preserve earlier results at their original revisions. Use Git history
   and short `methods/NAME/uses/` records for distinct uses or failures.
   The [uniform sphere study](studies/uniform_sphere.yaml) links the failed
   four-node check in `progress` and selects the successful 64-node check.
   Run `mceg state mceg/studies/uniform_sphere.yaml` to inspect both.

Aim for a few kilobytes per method. Keep large tables, logs, plots and
[trial stores](https://github.com/HajimeKawahara/mceg/blob/129c90b755aa9edf17101e570ebe6e099627dfe2/docs/en/trials.md)
in the study. Link public immutable evidence by revision or digest. Keep
private evidence private. No shared Python package or MCEG import is needed.
