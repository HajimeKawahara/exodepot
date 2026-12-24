# Upper response from limited absorption or covering area

How much signal can a fixed number of absorbers produce if the material
may move freely between velocities and rays? With positive cell costs c
and signed linear gains g, maximize

    sum(g f(x)) subject to x ≥ 0 and sum(c x) ≤ B.

Use f(x) = 1 − exp(−x) for optical depths. With f(x) = min(x, 1), the
variables are fractional coverages. Negative gains receive zero. Any
constraints on line shape, projected geometry and chemistry must be
imposed separately. Relaxing them gives a useful upper bound.
For a known interval of line centers and positive sample costs, see
[ordered absorption](../ordered_absorption/).

```python
from methods.absorption_budget.allocation import allocation

value, price = allocation([2., 4., -1.], [1., 2., .1], [0., 1., 3.], opacity=True)
```

The gains and costs broadcast into one set of cells. Budgets need not
be sorted. In this example the first two cells have equal efficiency
and each receives depth B/3. Both returned arrays have the budget
shape. Use common units for all costs and B. For a velocity-integrated
optical depth include both velocity bin width and projected area in c.

Sort by g/c once. With absorption and positive price p, positive depths
equal log(g/(pc)). Cumulative costs and weighted log efficiencies give
the active set and p for every budget. For fractional coverage fill cells
in that order up to their unit cap. At a breakpoint use a supporting
slope. For any budget b, the tangent value(B) + price(B) (b − B)
bounds the response from above. Independent groups with the same budget
can be combined by summing values and prices with nonnegative weights.

With the example inputs and B = 1e-20, the price rounds to 2. Subtracting
price times active cost from active gain gave zero in the
[original version](https://github.com/HajimeKawahara/exodepot/blob/b8b1762b80c355b257bbfd4361d51c1f7c1b9fbf/mceg/contracts/absorption_budget.yaml).
While only the top efficiency is active, evaluating the common absorption
with `expm1` recovers 2e-20. The original optimizer checks used larger
positive budgets.

Original NumPy implementation for finite, well-scaled inputs. Check
roundoff for very small budgets, extreme ratios or near ties. Numerical
tests use SciPy and pytest.

```sh
python -m pytest -q methods/absorption_budget/test_allocation.py
```

[Scoped MCEG record](../../mceg/contracts/absorption_budget.yaml)
