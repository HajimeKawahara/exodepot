# Detailed balance sensitivity

Which uncertain collisions move an observable while respecting detailed
balance? Give `paired_rates` the reversible collision matrices
`[..., from, to]` and a static list of groups such as
`[[(0, 1), (1, 2)], [(1, 2)]]`. Each log scale multiplies both directions
by the same exponential factor. Log scales add across overlapping groups.

`response(observable, rates, groups)` uses JAX forward differentiation
at zero log scales. Its last axis indexes groups. Put the population solve
and spectrum inside `observable` to propagate their response as well.
Keep unrelated radiative rates fixed inside that function. A driven
two-level example is in the tests.

This operation preserves existing pair ratios. It cannot correct
inconsistent input rates or infer rate uncertainties from data.
Adapted from the perturbation used by `relax_rates.Rates.columns` in the
exojax-escape Hα experiments.

Run the [example tests](test_paired.py) from the repository root with JAX, NumPy and pytest.

```sh
JAX_PLATFORMS=cpu python -m pytest -q methods/detailed_balance_sensitivity/test_paired.py
```

[Scoped MCEG record](../../mceg/contracts/detailed_balance_sensitivity.yaml)
