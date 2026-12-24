# Minimum positive production with local recycling

How much production must occur somewhere when other zones can destroy
the same quantity? For linear balances Bx − d, summing the positive parts
counts production without canceling it against negative balances.
For example, use B = diag(p) (I − K) and d = diag(p) j for a fixed
radiation response K, incident field j and nonnegative conversion weights p.

```python
from methods.positive_balance.balance import positive_sum

low, high, x = positive_sum([[1]], [.8], [[1], [-1]], [.2, -.2], 0, 1, .01)
assert abs(high-.5) < 1.e-6 and high-low < 1.e-6
```

The variables obey finite bounds of positive width and a specified
upper limit on the squared residual in whitened coordinates. Choose
a residual limit with slack at the best fit. The upper cost is realized
by the returned witness. For any weights w in [0,1] the linear cost
wᵀ(Bx − d) underestimates the positive sum. I use the clipped multipliers
of the auxiliary production inequalities to choose w and bound this
linear cost independently with [box_diagnostic](../box_diagnostic).

Inspect the bracket width. A poor fit to the auxiliary problem can
make it wide. Use moderate scales and check the witness. Floating point
tolerances, physical relevance of the balances and uncertainty in the
measurement model require separate assessment.

Use NumPy and SciPy with SLSQP multipliers, tested on SciPy 1.17.1.
Run `python -m pytest -q methods/positive_balance/test_balance.py`.
[Scoped MCEG record](../../mceg/contracts/positive_balance.yaml)
