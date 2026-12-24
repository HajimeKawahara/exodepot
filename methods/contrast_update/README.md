# Posterior updates from correlated spectral contrasts

Can a few linear measurements recover the posterior from a native
spectrum after fitting the bin means? Evaluate the additional Gaussian
likelihood on existing draws. Compare the change in log evidence, the
posterior weights and summaries of parameters of interest. Similar
evidence alone may conceal a shift in a parameter.

```python
import numpy as np
from contrasts import directions, update

# Three unit-variance pixels, with their mean already observed.
T = np.array([[1, -1, 0], [1, 1, -2]]) / np.sqrt([[2], [6]])
W = directions(T, [[1, 0, 0], [0, 1, 0]])
y = np.array([1., -1., 2.])
models = np.array([[1., 1., 1.], [0., -1., 0.], [2., 0., 3.]])
base = np.log([0.2, 0.3, 0.5])  # weights after the mean
args = W @ y, models @ W.T, W @ W.T
full = update(base, *args)
one = update(full.log_weights, *args, keep=[1], from_full=True)
print(one.log_change, one.ess, one.peak)
```

Use NumPy and SciPy. A [conditional basis](../conditional_spectra) `T`
must satisfy `T C Tᵀ = I` and `T C Bᵀ = 0` for native noise covariance
`C` and binning `B`. Supply fixed model differences as rows. The matched
filters `W` normalize the projected differences in white coordinates.
They can be correlated. Use the full `W C Wᵀ` in squared contrast units.
Choose directions independently of the held-out noise.

`update` takes one log weight per draw, a contrast observation vector,
predictions with one row per draw and the covariance. Pass `keep` as a
list of distinct column indices. The calculation includes the Gaussian
normalization in the supplied contrast coordinates. Different bases can
have different density units. Compare model odds in the same basis.
An empty subset leaves the base posterior unchanged. With `from_full`,
the input already includes **all** supplied contrasts. The log density
of the retained subset minus the joint log density removes the other
coordinates conditionally, accounting for their correlations.

Supply `reference` log weights on exactly the same draws to obtain
`KL(reference || updated)` in nats. Check effective sample size and peak
weight, especially after deleting a coordinate. Reweighting cannot recover
missing support. Dependent directions or a correlation eigenvalue at or
below 1e-12 require a smaller independent set.

Adapted from transmission spectroscopy work in
[exojax-examples](https://github.com/HajimeKawahara/exojax-examples).
[MIT license](../../LICENSE). Run from the ExoDepot root.

```sh
python -m pytest -q methods/contrast_update/test_contrasts.py
```

[Scoped MCEG record](../../mceg/contracts/contrast_update.yaml)
