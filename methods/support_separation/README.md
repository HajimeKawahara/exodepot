# Design a contrast against changing stellar spectra

Find a linear statistic that separates two families, including alternatives
too numerous to tabulate. Start with feasible columns of each family.
For any signed direction w provide both an achievable point x and an
upper bound on the largest value of wᵀx over the **entire** family.

For example, consider uncertain transit depths behind a grey stellar
disk. With a unit chord intensity the observed spectrum is divided by the
disk intensity. From the repository root run

```python
import numpy as np
from methods.stellar_mixture.mixture import support
from methods.support_separation.gap import search

disk = np.array([[1., .8], [1., .8]])
chord = np.ones((2, 1))

def star(y):
    def ask(w):
        s = support(w*y, disk, chord)
        return y * chord[:, s.chord] / (disk @ s.disk), s.upper
    return ask

a, b = np.array([2., 2.]), np.ones(2)
r = search(a[:, None], b[:, None], star(a), star(b))
np.testing.assert_allclose([r.lower, r.upper], np.sqrt(2.) * .75)
```

Whiten the channels and remove additive nuisance directions first.
Use the same map on every spectrum. For channel map M call the physical
support function with Mᵀw and return Mx. For independent visits evaluate
each visit separately at each **common** planet, sum those bounds and
maximize over planets. Assemble a feasible point using a single planet.
See [stellar mixtures](../stellar_mixture) for the flux assumptions.

At each step solve [finite separation](../spectral_separation) in the
span of the current columns relative to a common baseline. A feasible
pair of convex mixtures gives an upper bound on any unit linear gap.
For a candidate unit vector w the negative sum of support bounds at
−w on A and w on B gives an attainable lower bound. Add the returned
points and repeat. This is a cutting plane calculation with potentially
inexact support. Check the bracket even when the solver terminates.
If `weights` is absent, no positive gap was verified. The upper bound
does not apply to nonlinear tests. A loose bound, inaccurate callbacks,
an infeasible seed or numerical error can defeat this procedure.
Use well-scaled inputs and check the returned direction independently.

Original code under the repository [MIT license](../../LICENSE). Use
NumPy, SciPy and pytest. Test the synthetic examples with
`python -m pytest -q methods/support_separation`.
[Scoped verification](../../mceg/contracts/support_separation.yaml).
