# A stoichiometric budget for partial conversion

Can a proposed abundance change use only the available elements?
Start from extensive species amounts, for instance the output
`result.n` of ExoGibbs. Specify signed **net** molecular changes per
reaction and the fraction of each reaction's available extent.
Successive reactions may share reactants and products.

From the repository root with NumPy

```python
import numpy as np
from methods.reaction_path.progress import advance

# Dissociate part of A2, then form AB from the available A and B.
x = [2., 0., 1., 0.]  # A2, A, B, AB
formula = np.array([[2, 1, 0, 1], [0, 0, 1, 1]])
r = advance(x, [[-1, 2, 0, 0], [0, -1, -1, 1]], [.5, 1.], formula)
np.testing.assert_array_equal(r.amounts, [1., 1., 0., 1.])
np.testing.assert_allclose(r.mole_fractions, [1/3, 1/3, 0., 1/3])
np.testing.assert_allclose(formula @ r.amounts, formula @ x)
```

Rows of the change matrix are balanced integer reactions. Supply an
element by species formula matrix, including a charge row if required.
For each reaction take the minimum of the current amount divided by
the consumption coefficient over species consumed. Multiply by the
requested fraction and add the resulting extent times the row to the
amounts. This update conserves the supplied totals. Normalize once
after all reactions. Initial mole fractions are valid for a unit
initial amount. Include inert constituents to normalize the final gas.
Leading axes of amounts and fractions broadcast over samples or layers.

The calculation gives a sensitivity model. Reaction order is an input.
No kinetics, equilibrium, transport or steady state is inferred.
A change with no net consumption is outside the model. Use ordinary
small integer coefficients and well-scaled amounts in double precision.
Exhaustion can round a trace species to zero. For unstable results
check the limiting species, balance, reaction ordering and units.

Original implementation of reaction extent bookkeeping under the
repository MIT license. Test with
`python -m pytest -q methods/reaction_path/test_progress.py`.
