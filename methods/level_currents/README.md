# Net rates into groups of levels

Which processes feed a group of states after inverse reactions are included?
Supply nonnegative event counts per time or per volume and time with axes
`[..., process, from, to]`. Multiply coefficients by densities first.
Represent ionization and recombination with a reservoir in the same array.

```python
import numpy as np
from methods.level_currents.currents import group_currents

# A source pumps level 1, a cascade feeds 2 and the last transition closes the cycle.
events = np.zeros((3, 3, 3))
events[0, 0, 1] = events[1, 1, 2] = events[2, 2, 0] = 4
groups = [[False, True, True], [False, False, True]]
assert group_currents(events, groups).tolist() == [[4, 0, -4], [0, 4, -4]]
```

The output ends in `[group, process]`. Sum over processes to check
stationarity. Moving the boundary changes the attribution even at fixed
populations. For a steady line with both levels on opposite sides of
the boundary, the net downward photon count must balance the other
inflows into the group containing the upper level. Treat stimulated
emission and absorption consistently.

Internal events cancel by construction. Subtraction of large opposing
rates on one edge can still lose precision. This calculation gives signed
population currents. Heating rates require separate energy weights.
Run `python -m pytest -q methods/level_currents/test_currents.py` with
NumPy. See the [MCEG record](../../mceg/contracts/level_currents.yaml).
