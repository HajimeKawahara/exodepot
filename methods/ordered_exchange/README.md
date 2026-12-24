# Ordered light with extra emission and local loss

Bound a signed linear statistic of partially ordered line spectra.
Allow light from fast gas and negative line increments that break the
velocity order. Test the two tails together or each one independently.

```python
from methods.ordered_exchange.prices import exchange_bound

base, fast, loss = exchange_bound([-2, 1, 3], [2, -1, -3], radius=0)
assert abs(base - 2.) < 1e-12
```

On a centered odd velocity grid, round a bound on line centers up to
an integer radius m. With side 0 allow centers between −m and m.
With side +1 use only the upper limit m. With side −1 use only the
lower limit −m. A profile q respects the order if any sample closer
to every allowed center is at least as bright as the farther one.
For a single tail the implementation adds zero-weight padding to use
the symmetric [order oracle](../ordered_profiles/).

Use 0 ≤ q ≤ 1, nonnegative extra light a outside the center interval
and nonnegative loss l. Optionally cap sum(q + a − l) by budget.
For gain weights w, extra gain weights v (default w) and loss weights u,
the result guarantees up to numerical roundoff

    w·q + v·a + u·l ≤ base + fast·a + loss·l.

Use u = −w for a linear net signal. With a peak bound B in physical
units divide the physical sum limit by B and multiply base by B.
The returned prices still multiply a and l in physical units. Bound
a price dot product by the maximum price times the sum or the sum
of prices times the maximum. For a sampled integral include the grid
spacing. Apply the inequality to independent rows before combining.
The prices need not be optimal.

## Reason for the bound

At the area price p from [ordered_budget](../ordered_budget/), subtract
p from w and v, and add p to u. The support of the adjusted ordered
part plus p times the budget gives base. Keep only positive prices on
a and l. This relaxation does not require q + a ≤ 1.

One application has a net line d ≤ 1 and known nonnegative arrays E
and L. Suppose d ≥ −L and, for every ordered near and far pair i, j,

    d[j] − d[i] ≤ L[i] + E[j].

Take E = 0 on the permitted center interval. At i use q[i] equal to the
largest positive part of d[j] − E[j] over farther j including i itself.
Then q is ordered and the positive and negative parts of d − q satisfy
a ≤ E and l ≤ L. Physical transfer assumptions needed for E and L
must be checked independently.

Original NumPy implementation using the SciPy-backed budget oracle.
Verify small cases against dense linear programs. Check finite sampling,
physical assumptions and floating point scaling in any new application.

```sh
python -m pytest -q methods/ordered_exchange/test_prices.py
```

[Scoped MCEG record](../../mceg/contracts/ordered_exchange.yaml)
