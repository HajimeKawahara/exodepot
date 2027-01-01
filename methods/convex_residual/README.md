# Can a shared mixture satisfy every residual limit?

Supply one row per model and one column per signed residual. Divide each
residual by its positive limit first if limits differ. Minimize the
largest absolute component of a mixture with nonnegative weights
summing to one. All channels share the same weights.

```python
from methods.convex_residual.minimax import solve, check

s = [[6, -1], [2, -5]]
r = solve(s)
assert r.lower <= 3.5 <= r.upper and r.upper - r.lower < 1e-12
exact = check(s, [1, -1], [3, 5])
assert exact.lower == exact.upper == 3.5
```

The upper bound uses a feasible mixture. For the lower bound normalize
a signed contrast by its absolute sum. Its smallest response among all
rows bounds the worst absolute error from below for every mixture. A
strict lower bound above the limit rules out that finite hull. An upper
bound at or below the limit gives a witness. Otherwise the test is
inconclusive. Use NumPy and SciPy to propose the two vectors by linear
programming. Replay either proposed pair with `check`. It normalizes
the vectors and uses exact rational arithmetic on the supplied numbers.
A float represents its stored binary value. Use strings for exact
decimal values. Check the gap when scales differ or columns are nearly
dependent.

The bound assumes residuals mix linearly, including any instrument
response. Logarithms, independently changing coverage and physical
coupling between components can invalidate this assumption. No errors
in the input templates are covered. For a covariance-weighted distance
between two families see [spectral separation](../spectral_separation/).
For two concave scores see [score tradeoff](../score_tradeoff/).

Run `python -m pytest -q methods/convex_residual` from the repository root.
