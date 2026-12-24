# Can a slowing particle supply enough excitations?

`yield_ceiling` bounds the expected number of selected events per unit
injected energy. It allows secondary particles and energy-conserving
splits. The medium and the rates are fixed for the whole tree.

For example use electron energy E in eV. At each energy knot supply
E times the excitation rate per path length and E times the continuous
stopping power in eV per path length. Both may be divided by the same
positive density. Check that the first table is piecewise linear, that
the second is positive and nondecreasing **between** knots, and that the
grid covers every accessible energy at or above the minimum event cost.
The function can only check knot values. Independently bounded channels
can double-count energy when combined.

```python
from ceiling import yield_ceiling

x = [1., 2., 4., 7.]
bound = yield_ceiling(x, [0., 0., 2., 1.], [1., 2., 3., 3.], 2.)
print(4 * bound[2])  # at most 4/3 expected events for a 4 eV injection
```

Each interval supplies an upper bound on the event intensity relative
to the continuous loss. Take the larger weighted rate at its endpoints
and divide by the weighted loss at the left endpoint. Let B be the
largest such ratio through the injected energy. The event count N has
expectation at most B times the expected integrated continuous loss.
Each event costs at least Δ. If all descendants together start with
energy E and acquire no new energy, their continuous loss is at most
E − ΔN. Hence the mean count is at most E B / (1 + ΔB).
Use the next higher energy knot for intermediate injections.
Individual random realizations may exceed the mean bound.
Superelastic collisions, acceleration, spatial changes of medium or
energy diffusion require other assumptions.

Run `python -m pytest -q test_ceiling.py` with NumPy and pytest. Tests
include a branching recurrence, interval interiors and malformed data.
